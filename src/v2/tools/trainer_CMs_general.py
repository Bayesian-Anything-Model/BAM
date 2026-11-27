from typing import Union, List, Tuple, Dict
from collections import defaultdict
from abc import ABC
from omegaconf import OmegaConf, DictConfig
import matplotlib.pyplot as plt
from collections import defaultdict
import hydra
import numpy as np
import time
import os 

cwd = os.getcwd()

from src.v2.models.discriminator import get_discriminator
from src.v2.physics.forward_models import PhysicsModels, get_physics_model
from src.v2.physics.stacked_sbm_physics import StackedJointPhysics
from src.v2.datasets.utils import inv_im_transform
from src.v2.tools.losses import get_losses
from src.v2.scheduler.scheduler import SIScheduler
from src.v2.utils.callbacks import TrainingLogger, EMACallbackModule, SaveLoadModel
from src.v2.tools.evaluation import MetricsEvaluator
from src.v2.utils.distributed_system import is_main_process
from src.v2.utils.utils import clean_wandb_file
from src.v2.models.features_extractors import  get_extractor
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from pyiqa import create_metric 
import torch.nn.functional as F

from dotenv import load_dotenv
import logging
import cv2
import math

load_dotenv()

CM_START_STEP = 1500
UPDATE_STEPS = 3

def print_gpu_memory():
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9
    return allocated, reserved, max_allocated

def ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Differentiable SSIM loss:

        L_SSIM = 1 - SSIM(pred, target)

    Inputs are assumed to be in [-1, 1] and are internally converted to [0, 1].
    """
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError(
            f"SSIM expects BCHW tensors, got {pred.shape=} and {target.shape=}."
        )

    if pred.shape != target.shape:
        raise ValueError(
            f"SSIM inputs must have the same shape, got "
            f"{pred.shape=} and {target.shape=}."
        )

    if window_size % 2 == 0:
        raise ValueError("SSIM window_size must be odd.")

    if min(pred.shape[-2:]) < window_size:
        raise ValueError(
            f"SSIM window_size={window_size} is larger than the input "
            f"spatial size {pred.shape[-2:]}."
        )

    # SSIM constants assume data in [0, data_range].
    pred_01 = pred.add(1.0).div(2.0).clamp(0.0, 1.0)
    target_01 = target.detach().add(1.0).div(2.0).clamp(0.0, 1.0)

    # Compute SSIM statistics in float32 for numerical stability under AMP.
    pred_01 = pred_01.float()
    target_01 = target_01.float()

    channels = pred_01.shape[1]

    coordinates = torch.arange(
        window_size,
        device=pred_01.device,
        dtype=pred_01.dtype,
    )
    coordinates = coordinates - (window_size - 1) / 2.0

    gaussian_1d = torch.exp(
        -(coordinates.square()) / (2.0 * sigma**2)
    )
    gaussian_1d = gaussian_1d / gaussian_1d.sum()

    gaussian_2d = torch.outer(gaussian_1d, gaussian_1d)
    window = gaussian_2d.expand(
        channels, 1, window_size, window_size
    ).contiguous()

    padding = window_size // 2

    mu_pred = F.conv2d(
        pred_01,
        window,
        padding=padding,
        groups=channels,
    )
    mu_target = F.conv2d(
        target_01,
        window,
        padding=padding,
        groups=channels,
    )

    mu_pred_sq = mu_pred.square()
    mu_target_sq = mu_target.square()
    mu_pred_target = mu_pred * mu_target

    sigma_pred_sq = (
        F.conv2d(
            pred_01.square(),
            window,
            padding=padding,
            groups=channels,
        )
        - mu_pred_sq
    ).clamp_min(0.0)

    sigma_target_sq = (
        F.conv2d(
            target_01.square(),
            window,
            padding=padding,
            groups=channels,
        )
        - mu_target_sq
    ).clamp_min(0.0)

    sigma_pred_target = (
        F.conv2d(
            pred_01 * target_01,
            window,
            padding=padding,
            groups=channels,
        )
        - mu_pred_target
    )

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (
        (2.0 * mu_pred_target + c1)
        * (2.0 * sigma_pred_target + c2)
    )
    denominator = (
        (mu_pred_sq + mu_target_sq + c1)
        * (sigma_pred_sq + sigma_target_sq + c2)
    )

    ssim_map = numerator / denominator.clamp_min(eps)

    return (1.0 - ssim_map).mean()

def channel_norm_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-6,
    one_sided: bool = False,
) -> torch.Tensor:
    """
    Match the spatial L2 norm of each image channel.

    The loss is computed independently for every sample and channel:

        relative_error[b, c]
            = (||pred[b,c]||_2 - ||target[b,c]||_2)
              / (||target[b,c]||_2 + eps)

    Args:
        pred:
            Predicted images with shape [B, C, H, W].
        target:
            Ground-truth images with shape [B, C, H, W].
        eps:
            Numerical stabilization.
        one_sided:
            If False, penalize both excessive and insufficient channel norms.
            If True, penalize only predicted norms larger than GT norms.

    Returns:
        Scalar channel-norm loss.
    """
    target = target.detach()

    pred_norm = torch.linalg.vector_norm(
        pred.float(),
        ord=2,
        dim=(-2, -1),
    )

    target_norm = torch.linalg.vector_norm(
        target.float(),
        ord=2,
        dim=(-2, -1),
    )

    relative_error = (
        pred_norm - target_norm
    ) / target_norm.clamp_min(eps)

    if one_sided:
        relative_error = F.relu(relative_error)

    return relative_error.square().mean()

class Trainer(ABC):
    def __init__(
            self, 
            model   :nn.Module,
            si_scheduler: SIScheduler,
            dphys:PhysicsModels, 
            *,
            trainloader, 
            testloader, 
            device  :torch.device, 
            cfg :DictConfig,
            ema_model   :EMACallbackModule=None,
            traininglogger  :TrainingLogger=None,
            load_save_model :SaveLoadModel=None,
            model_pretrained    :nn.Module=None,
            **kwargs
        ):
        r"""
        Docstring for __init__
        
        :param dphys: Description
        :type dphys: PhysicsModels
        :param trainloader: Description
        :param testloader: Description
        :param device: Description
        :type device: torch.device
        :param cfg: Description
        :type cfg: DictConfig
        """
        self.cfg = cfg
        self.device=device
        self.dphys=dphys
        self.trainloader = trainloader
        self.testloader = testloader
        self.count_steps=0
        self.epoch_resumed=0
        self.sigma_data=self.cfg.diffusion.sigma_data
        self.used_wandb = self.cfg.logs.used_wandb
        self.kwargs=kwargs

        # acceptance rate for lagrangian loss
        self.acc_rate = []
        self.reject_rate = []

        # Scheduler
        self.scheduler = si_scheduler

        # Consistency RAM & Discriminator
        self.model = model
        self._model_core()._set_finetune_layers()
        self.discriminator = get_discriminator(
            name=self.cfg.discriminator.name, 
            cfg=self.cfg, 
            device= self.device
        ) 

        # losses CRAM
        self.criterion_mse = nn.MSELoss()
        self.criterion_l1 = nn.L1Loss()
        self.criterion_lpips = create_metric('lpips', net='vgg', as_loss=True).to(self.device)

        # set models on device
        self.model.to(device=self.device)
        self.discriminator.to(device=self.device)
        self._wrap_distributed_if_needed()

        # loss Discriminator
        self.losses = get_losses(name=self.cfg.discriminator.name, cfg=self.cfg, discriminator=self.discriminator, **kwargs)

        # set optimizer
        self._set_optimizers()

        # callback save and load model
        self.load_save_model=load_save_model if load_save_model is not None else SaveLoadModel(device=self.device, cfg=self.cfg)
        self.traininglogger = traininglogger if traininglogger is not None else TrainingLogger(
                                                            log_interval=self.cfg.logs.log_interval, 
                                                            used_wandb=self.cfg.logs.used_wandb
                                                        )
        self.ema_model = ema_model if ema_model is not None else EMACallbackModule(model=self.model, ema_decay=self.cfg.model.ema_decay)
        self.metrics_evaluator = MetricsEvaluator(device=self.device)


        # dino model 
        self.feature_extractor = get_extractor(name=self.cfg.features.name, cfg=self.cfg)
        self.feature_extractor.eval()

        # jepa model for feature loss
        if self.cfg.train.used_ijepa_feats_loss:
            self.ijepa_feature_extractor = get_extractor(name="ijepa", cfg=self.cfg)
            self.ijepa_feature_extractor.eval()

        # time gate for lpips loss
        self.thresold_time_gate = self.cfg.train.get("thresold_time_gate", 0.5)
        self.integral_type = self.cfg.integrate_velocity.get("method", "euler")

        # wandb logging: accumulate metrics over n steps before logging averages
        self.wandb_log_interval = self.cfg.logs.get("wandb_log_interval", 50)
        self._wandb_buffer: Dict[str, list] = defaultdict(list)

        # General-problem training support.  If cfg.problems is a general_config
        # block or cfg.list_problems is present, we sample a physics operator
        # at every batch, as in the baseline trainer.  In general_config mode,
        # cfg.problems is rewritten to the active leaf before constructing dphys.
        OmegaConf.set_struct(self.cfg, False)
        self._ensure_problem_configs()
        self.problem_names = self._configured_problem_names()
        self.problem_probs = self._configured_problem_probs(self.problem_names)
        self.general_problem_training = len(self.problem_names) > 1
        self.phys_name = self.problem_names[0]
        self.stacked_dphys = getattr(self._model_core(), "stacked_dphys", None)

        if self.general_problem_training and is_main_process():
            print(
                f"[trainer] alternating physics problems={self.problem_names} "
                f"with probs={self.problem_probs.tolist()}"
            )
        elif is_main_process():
            print(f"[trainer] fixed physics problem={self.phys_name}")

    def _unwrap_module(self, module: nn.Module) -> nn.Module:
        return module.module if hasattr(module, "module") else module

    def _model_core(self) -> nn.Module:
        return self._unwrap_module(self.model)

    def _wrap_distributed_if_needed(self) -> None:
        if not self.cfg.setup.distributed:
            return
        local_rank = int(self.cfg.setup.local_rank)
        self.model = DDP(
            self.model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
        self.discriminator = DDP(
            self.discriminator,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )

    def _as_plain_list(self, value):
        if value is None:
            return []
        if isinstance(value, (str, int, float)):
            return [value]
        try:
            return list(value)
        except TypeError:
            return [value]

    def _node_has_name(self, node) -> bool:
        return OmegaConf.select(node, "name", default=None) is not None

    def _ensure_problem_configs(self) -> None:
        """
        Preserve a general_config problem bank under cfg.problem_configs.

        The v2 physics constructors expect cfg.problems to be a single active
        problem config, e.g. cfg.problems.sigma_kernel for deblurring.  With
        defaults: problems: general_config, cfg.problems is instead a bank
        containing deb/sr/inp/demosaic.  We keep that bank under
        cfg.problem_configs and later rewrite cfg.problems to the sampled leaf.
        """
        OmegaConf.set_struct(self.cfg, False)

        if OmegaConf.select(self.cfg, "problem_configs", default=None) is not None:
            return

        problems = OmegaConf.select(self.cfg, "problems", default=None)
        if problems is None:
            return

        # Already fixed/single-problem style.
        if self._node_has_name(problems):
            return

        try:
            keys = list(problems.keys())
        except Exception:
            keys = []

        has_problem_children = False
        for key in keys:
            try:
                if self._node_has_name(problems[key]):
                    has_problem_children = True
                    break
            except Exception:
                continue

        if has_problem_children:
            bank = OmegaConf.create(OmegaConf.to_container(problems, resolve=False))
            OmegaConf.update(self.cfg, "problem_configs", bank, force_add=True)

    def _find_problem_config_in_bank(self, bank, phys_name: str):
        if bank is None:
            return None

        phys_name = str(phys_name)

        # Direct key match, useful if list_problems contains deb/sr/inp keys.
        if OmegaConf.select(bank, phys_name, default=None) is not None:
            return OmegaConf.select(bank, phys_name)

        try:
            keys = list(bank.keys())
        except Exception:
            keys = []

        # Registered physics-name match, e.g. deb.name == deblurring.
        for key in keys:
            node = bank[key]
            node_name = OmegaConf.select(node, "name", default=None)
            if str(node_name) == phys_name:
                return node

        return None

    def _activate_problem_config(self, phys_name: str) -> str:
        """
        Rewrite cfg.problems to the selected single-problem leaf and return the
        registered physics name.  This keeps forward_models.py compatible with
        both single-problem and general_config training.
        """
        OmegaConf.set_struct(self.cfg, False)
        self._ensure_problem_configs()

        bank = OmegaConf.select(self.cfg, "problem_configs", default=None)
        if bank is None:
            current_name = OmegaConf.select(self.cfg, "problems.name", default=None)
            if current_name is None:
                raise ValueError("Fixed-problem config must define cfg.problems.name.")
            return str(current_name)

        selected = self._find_problem_config_in_bank(bank, phys_name)
        if selected is None:
            available = []
            try:
                for key in bank.keys():
                    node_name = OmegaConf.select(bank[key], "name", default=None)
                    available.append(f"{key}:{node_name}")
            except Exception:
                pass
            raise ValueError(
                f"Could not find problem config for {phys_name!r} in cfg.problem_configs. "
                f"Available entries: {available}"
            )

        selected_copy = OmegaConf.create(OmegaConf.to_container(selected, resolve=False))
        if OmegaConf.select(selected_copy, "name", default=None) is None:
            OmegaConf.update(selected_copy, "name", str(phys_name), force_add=True)

        OmegaConf.update(self.cfg, "problems", selected_copy, force_add=True)
        return str(OmegaConf.select(self.cfg, "problems.name"))

    def _configured_problem_names(self) -> List[str]:
        self._ensure_problem_configs()

        list_problems = OmegaConf.select(self.cfg, "list_problems", default=None)
        if list_problems is not None:
            names = [str(x) for x in self._as_plain_list(list_problems)]
            if len(names) > 0:
                return names

        bank = OmegaConf.select(self.cfg, "problem_configs", default=None)
        if bank is not None:
            names: List[str] = []
            for key in bank.keys():
                node_name = OmegaConf.select(bank[key], "name", default=None)
                names.append(str(node_name) if node_name is not None else str(key))
            if len(names) > 0:
                return names

        fixed_name = OmegaConf.select(self.cfg, "problems.name", default=None)
        if fixed_name is not None:
            return [str(fixed_name)]

        raise ValueError(
            "Could not infer physics problems from cfg. Expected either "
            "cfg.problems.name, cfg.list_problems, or a general problem bank "
            "under cfg.problems / cfg.problem_configs."
        )

    def _configured_problem_probs(self, problem_names: List[str]) -> np.ndarray:
        # Prefer explicit probabilities/weights if present.
        candidates = [
            "problem_probs",
            "problem_weights",
            "problems.probs",
            "problems.weights",
            "train.problem_probs",
            "train.problem_weights",
        ]
        raw = None
        for key in candidates:
            raw = OmegaConf.select(self.cfg, key, default=None)
            if raw is not None:
                break

        if raw is not None:
            probs = np.asarray([float(x) for x in self._as_plain_list(raw)], dtype=np.float64)
            if probs.shape[0] != len(problem_names):
                raise ValueError(
                    f"Configured problem probabilities have length {probs.shape[0]}, "
                    f"but there are {len(problem_names)} problems: {problem_names}."
                )
        elif len(problem_names) == 4:
            # Baseline default: deblurring, SR, inpainting, demosaicing.
            probs = np.asarray([0.5, 0.25, 0.125, 0.125], dtype=np.float64)
        else:
            probs = np.ones(len(problem_names), dtype=np.float64)

        probs = probs / probs.sum()
        return probs

    def _set_current_physics(self, phys_name: str) -> None:
        requested_phys_name = str(phys_name)

        # Critical compatibility step: cfg.problems must be a leaf problem
        # config before get_physics_model calls forward_models.py.
        self.phys_name = self._activate_problem_config(requested_phys_name)

        self.dphys = get_physics_model(name=self.phys_name, cfg=self.cfg, device=self.device)
        self.stacked_dphys = StackedJointPhysics(physics=self.dphys, device=self.device, cfg=self.cfg)

        if hasattr(self.dphys, "eval"):
            self.dphys.eval()

        # Keep all model references synchronized with the currently sampled
        # physics.  The RAM sees the current operator through stacked_dphys.
        model_core = self._model_core()
        if hasattr(model_core, "dphys"):
            model_core.dphys = self.dphys
        if hasattr(model_core, "stacked_dphys"):
            model_core.stacked_dphys = self.stacked_dphys
        if hasattr(self.ema_model, "ema_model"):
            if hasattr(self.ema_model.ema_model, "dphys"):
                self.ema_model.ema_model.dphys = self.dphys
            if hasattr(self.ema_model.ema_model, "stacked_dphys"):
                self.ema_model.ema_model.stacked_dphys = self.stacked_dphys

    def _prepare_batch_physics(self, mode: str = "train") -> str:
        if mode == "train" and self.general_problem_training:
            phys_name = str(np.random.choice(self.problem_names, p=self.problem_probs))
        elif self.general_problem_training:
            phys_name = str(OmegaConf.select(self.cfg, "eval_problem", default=self.problem_names[0]))
            if phys_name not in self.problem_names:
                raise ValueError(
                    f"eval_problem={phys_name!r} is not in configured problems {self.problem_names}."
                )
        else:
            # Ignore eval_problem in fixed-problem runs to remain fully backward compatible.
            phys_name = self.problem_names[0]

        self._set_current_physics(phys_name=phys_name)
        return self.phys_name

    def _problem_log_dict(self) -> Dict[str, float]:
        return {f"problem/{name}": 1.0 if name == self.phys_name else 0.0 for name in self.problem_names}

    # Set optimizers
    def _set_optimizers(self):
        discriminator_params = list(filter(lambda p: p.requires_grad, self.discriminator.parameters()))
        model_core = self._model_core()
        model_params = list(filter(lambda p: p.requires_grad, model_core.ram.parameters()))
        if self.cfg.train.used_tangent_loss:
            cram_t_emb = list(filter(lambda p: p.requires_grad, model_core.logvar_net.parameters()))

        # ---> optimizers 
        #
        if self.cfg.train.used_tangent_loss:       
            self.optimizer_cram = torch.optim.Adam(
                [
                    {"params":model_params}, 
                    {"params":cram_t_emb,"lr":self.cfg.train.lr_cram*0.01}
                ], 
                lr=self.cfg.train.lr_cram,  
                weight_decay=self.cfg.train.weight_decay, 
                betas=(0.9, 0.999)
            )
        else:
            self.optimizer_cram = torch.optim.AdamW(
                model_params, 
                lr=self.cfg.train.lr_cram*1e-1,  
                weight_decay=self.cfg.train.weight_decay, 
                betas=(0.9, 0.999)
            )
        self.optimizer_disc = torch.optim.AdamW(
            discriminator_params,  
            lr=self.cfg.train.lr_disc,  
            weight_decay=self.cfg.train.weight_decay_disc, 
            betas=(0.9, 0.999)
        )

    def _compute_total_grad_norm(self, module: nn.Module) -> float:
        total_sq_norm = 0.0
        for param in module.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            total_sq_norm += torch.sum(grad * grad).item()
        return math.sqrt(total_sq_norm)

    def _compute_layer_grad_norms(
        self, 
        module: nn.Module, 
        prefix: str = "grad_norm_cram_layer"
    ) -> Dict[str, float]:
        layer_sq_norms = defaultdict(float)
        for name, param in module.named_parameters():
            if param.grad is None:
                continue
            layer_name = name.rsplit(".", 1)[0] if "." in name else name
            grad_sq_norm = torch.sum(param.grad.detach() * param.grad.detach()).item()
            layer_sq_norms[layer_name] += grad_sq_norm
        return {f"{prefix}/{layer_name}": math.sqrt(sq_norm) for layer_name, sq_norm in layer_sq_norms.items()}
    
    def curriculum_weight_schedule(self, count_steps, steps, weight):
        start_step = steps
        if weight == 0:
            return 0.0
        else:
            input = torch.tensor(0.1*(count_steps - start_step))
            return nn.Sigmoid()(input) * weight
    def mse_weight_schedule(self, count_steps):
        mse_end_step = self.cfg.train.steps_mse 
        if self.cfg.train.mse_weight == 0:
            return 0.0
        else:
            f = lambda t: (1-self.cfg.train.alpha_mse)**int(t/mse_end_step)
            input = torch.tensor(f(count_steps))
            return input * self.cfg.train.mse_weight
        
    def gating_time(self, timestep :torch.Tensor, threshold: float = 0.85):
        timestep = timestep.flatten()[0]
        return 1 * torch.exp(-4 * timestep)

    def _buffer_wandb_log(self, data: dict) -> None:
        """Accumulate scalar metrics for averaged wandb logging."""
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                self._wandb_buffer[key].append(value.item())
            elif isinstance(value, (int, float)):
                self._wandb_buffer[key].append(float(value))

    def _flush_wandb_log(self, step: int) -> None:
        """Average buffered metrics and log to wandb, then clear buffer."""
        if not self._wandb_buffer:
            return
        import wandb
        averaged = {k: sum(v) / len(v) for k, v in self._wandb_buffer.items()}
        if is_main_process():
            wandb.log(averaged, step=step)
        self._wandb_buffer.clear()

    def _expand_time_like(self, a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        a = a.to(device=ref.device, dtype=ref.dtype)
        while a.ndim < ref.ndim:
            a = a.unsqueeze(-1)
        return a
    
    def integrate_velocity(
        self,
        state: torch.Tensor,
        F_theta: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
        style: str = "euler",
        clamp: bool = True,
    ) -> torch.Tensor:
        """
        SI flow-map parameterization:
            X_{s,t}(x_s) = x_s + (t-s) v_{s,t}(x_s).

        TrigFlow integration is intentionally unsupported here.
        """
        if style != "euler":
            raise ValueError("SI/LSD training only supports style='euler'.")
        delta = end - start
        delta = self._expand_time_like(delta, state)
        end_state = state + delta * F_theta
        return end_state.clamp(-1.0, 1.0) if clamp else end_state

    def d_state_ds(
        self,
        state: torch.Tensor,
        F_theta: torch.Tensor,
        dF_theta_ds: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
        style: str = "euler",
        sg: bool = False,
    ) -> torch.Tensor:
        """
        Legacy helper for Euler maps. The Lagrangian loss below uses
        torch.func.jvp directly on the whole map X_{s,t}; this function is kept
        for compatibility with older experiments.
        """
        if style != "euler":
            raise ValueError("SI/LSD training only supports style='euler'.")
        if sg:
            dF_theta_ds = dF_theta_ds.detach()
        delta = self._expand_time_like(end - start, state)
        return F_theta + delta * dF_theta_ds

    def model_velocity_wrapper(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
        mode: str = "train",
    ) -> torch.Tensor:
        """
        Evaluate the flow-map velocity network.

        The stacked operator already normalizes [y_t, x_t], so we no longer
        divide by sigma_data here. The output is rescaled by
        conditioning.velocity_output_scale to keep the same physical units as x.
        """
        model_core = self._model_core()
        stacked_input = model_core.stacked_dphys(
            y=y,
            xt=x,
            t=start,
            s=end,
            x_shape=x.shape,
        )
        out = self.model(
            input=stacked_input,
            t=start,
            s=end,
            mode=mode,
            logvar_out=False,
        )
        if isinstance(out, tuple):
            F_theta, feats = out[0], out[1]
        else:
            F_theta, feats = out, None

        velocity_output_scale = float(
            self.cfg.get("conditioning", {}).get("velocity_output_scale", self.sigma_data)
        )
        return velocity_output_scale * F_theta, feats

    def model_wrapper_ema(
        self,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
    ) -> torch.Tensor:
        model_core = self._model_core()
        stacked_input = model_core.stacked_dphys(
            y=y_t,
            xt=x_t,
            t=start,
            s=end,
            x_shape=x_t.shape,
        )
        out = self.ema_model.ema_model(
            input=stacked_input,
            t=start,
            s=end,
            logvar_out=False,
            mode="eval",
        )
        F_theta = out[0] if isinstance(out, tuple) else out
        velocity_output_scale = float(
            self.cfg.get("conditioning", {}).get("velocity_output_scale", self.sigma_data)
        )
        return velocity_output_scale * F_theta

    def Lagrangian_loss(
        self,
        batch: torch.Tensor,
        Ax: torch.Tensor,
        y: torch.Tensor,
        y_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        count_steps: int,
        noise_y: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], torch.Tensor, torch.Tensor | None]:
        """
        Branch-sampled SI/LSD loss with convention:

            t = 0: data
            t = 1: noise

        Before steps_lagrangian:
            compute only the diagonal flow-matching branch.

        After steps_lagrangian:
            with probability lagrangian_offdiag_prob, compute only the off-diagonal LSD branch;
            otherwise compute only the diagonal branch.

        Crucial point:
            Auxiliary losses are always computed on the x_pred produced by the selected branch,
            so gradients flow through the same velocity used by the selected main objective.
        """

        dict_loss: Dict[str, float] = {}
        loss = batch.new_zeros(())
        logvar = None

        # ------------------------------------------------------------------
        # Helpers
        # ------------------------------------------------------------------
        def expand_time_like(a: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
            a = a.to(device=ref.device, dtype=ref.dtype)
            while a.ndim < ref.ndim:
                a = a.unsqueeze(-1)
            if a.shape[0] == 1 and ref.shape[0] != 1:
                a = a.repeat(ref.shape[0], *[1] * (ref.ndim - 1))
            return a

        def flow_step(
                state: torch.Tensor,
                velocity: torch.Tensor,
                start: torch.Tensor,
                end: torch.Tensor,
                clamp: bool = False,
            ) -> torch.Tensor:
            delta = expand_time_like(end - start, state)
            out = state + delta * velocity
            return out.clamp(-1.0, 1.0) if clamp else out

        def scalar_weight_after_start(weight: float, start_step: int, schedule: bool = True) -> float:
            weight = float(weight)
            if weight <= 0.0:
                return 0.0
            if count_steps < int(start_step):
                return 0.0
            if schedule:
                w = self.curriculum_weight_schedule(count_steps, int(start_step), weight)
                return float(w.detach().cpu().item()) if torch.is_tensor(w) else float(w)
            return weight

        zero = torch.zeros_like(t)

        def local_std(x: torch.Tensor, kernel_size: int, eps: float = 1e-8) -> torch.Tensor:
            mean = F.avg_pool2d(x, kernel_size, stride=kernel_size)
            mean_sq = F.avg_pool2d(x.square(), kernel_size, stride=kernel_size)
            var = (mean_sq - mean.square()).clamp_min(eps)
            return torch.sqrt(var)


        def excessive_contrast_loss(
            pred: torch.Tensor,
            target: torch.Tensor,
            kernel_sizes=(16, 32, 64),
            margin: float = 0.05,
            std_floor: float = 0.02,
        ) -> torch.Tensor:
            target = target.detach()
            losses = []

            for kernel_size in kernel_sizes:
                if min(pred.shape[-2:]) < kernel_size:
                    continue

                pred_std = local_std(pred, kernel_size)
                target_std = local_std(target, kernel_size)

                excess = pred_std - (1.0 + margin) * target_std
                normalized_excess = F.relu(excess) / (target_std + std_floor)
                losses.append(normalized_excess.square().mean())

            # Also control global contrast.
            pred_std = pred.std(dim=(-2, -1), keepdim=True, unbiased=False)
            target_std = target.std(dim=(-2, -1), keepdim=True, unbiased=False)

            excess = pred_std - (1.0 + margin) * target_std
            normalized_excess = F.relu(excess) / (target_std + std_floor)
            losses.append(normalized_excess.square().mean())

            return torch.stack(losses).mean()

        # ------------------------------------------------------------------
        # Branch decision
        # ------------------------------------------------------------------
        lagrangian_enabled = "lagrangian" in self.cfg.train.get("consistency_loss", "").lower()
        offdiag_weight_cfg = float(self.cfg.train.get("lagrangian_weight", 0.0))
        diag_weight_cfg = float(self.cfg.train.get("lagrangian_diag_weight", 0.0))
        steps_lagrangian = int(self.cfg.train.get("steps_lagrangian", 0))
        offdiag_prob = float(self.cfg.train.get("lagrangian_offdiag_prob", 0.25))

        min_time_gap = float(self.cfg.train.get("lagrangian_min_time_gap", 1.0e-4))
        t_min = float(self.cfg.diffusion.get("t_min", 0.0))

        can_use_offdiag = (
            lagrangian_enabled
            and offdiag_weight_cfg > 0.0
            and count_steps >= steps_lagrangian
            and bool(torch.all(t.detach() > t_min + min_time_gap).item())
        )

        use_offdiag = can_use_offdiag and (torch.rand((), device=t.device).item() < offdiag_prob)

        pred_feats = None

        # ------------------------------------------------------------------
        # Branch A: off-diagonal LSD only.
        #
        # We use the reverse-oriented map X_{t,s}, with s < t, since our
        # convention is t=0 data and t=1 noise and you want to predict towards 0.
        #
        #     X_{t,s}(x_t) = x_t + (s-t) v_{t,s}(x_t)
        #
        # Lagrangian condition with respect to endpoint s:
        #
        #     partial_s X_{t,s}(x_t) = v_{s,s}(X_{t,s}(x_t)).
        #
        # Then we reuse the same v_{t,s} to form:
        #
        #     x_pred = x_t + (0-t) v_{t,s}(x_t).
        # ------------------------------------------------------------------
        if use_offdiag:
            branch = "offdiag"

            t_detached = t.detach()
            s_max = torch.clamp(t_detached[:1] - min_time_gap, min=t_min)

            u = torch.rand_like(t_detached[:1])
            # Power law sampling: weight more towards t_min
            power = 4.0  # Exponent for power law (higher = more weight on t_min)
            s = t_min + (u ** power) * (s_max - t_min)
            s = s.repeat(t.shape[0], *[1] * (t.ndim - 1)).detach()

            if noise_y is None:
                noise_y = torch.randn_like(Ax.detach())

            y_s = self.scheduler.sample_yt(
                Ax=Ax.detach(),
                timestep=s.float(),
                noise_y=noise_y,
                mode="train",
            )

            s_end = s.clone().requires_grad_(True)

            def flow_map_t_to_s(s_var: torch.Tensor):
                F_theta_ts, _ = self.model_velocity_wrapper(
                    x=x_t,
                    y=y_t,
                    start=t,
                    end=s_var,
                    mode="train",
                )
                X_ts = flow_step(
                    state=x_t,
                    velocity=F_theta_ts,
                    start=t,
                    end=s_var,
                    clamp=False,
                )
                return X_ts, F_theta_ts

            # (X_ts, F_theta_selected), (dX_ds, _) = torch.func.jvp(
            #     func=flow_map_t_to_s,
            #     primals=(s_end,),
            #     tangents=(torch.ones_like(s_end),),
            # )
            (X_ts, F_theta_selected), (dX_ds, _) = torch.autograd.functional.jvp(
                func=flow_map_t_to_s,
                inputs=(s_end,),
                v=(torch.ones_like(s_end),),
                create_graph=True,
                strict=False,
            )

            with torch.no_grad():
                teacher_F_theta_ss = self.model_wrapper_ema(
                    x_t=X_ts.detach(),
                    y_t=y_s.detach(),   # MODIFIED TO TEST!! IT SHOULD BE y_s
                    start=s_end.detach(),
                    end=s_end.detach(),
                )

            main_loss = self.criterion_mse(dX_ds, teacher_F_theta_ss)
            main_weight = scalar_weight_after_start(
                offdiag_weight_cfg,
                steps_lagrangian,
                schedule=True,
            )

            loss = loss + main_weight * main_loss

            # Use the same v_{t,s} that entered the LSD branch.
            # x_pred = flow_step(
            #     state=x_t,
            #     velocity=F_theta_selected,
            #     start=t,
            #     end=zero,
            #     clamp=True,
            # )

            x_pred_raw = flow_step(
                state=x_t,
                velocity=F_theta_selected,
                start=t,
                end=zero,
                clamp=False,
            )

            x_pred = x_pred_raw.clamp(-1.0, 1.0)

            dict_loss["train/off_diagonal_lsd_loss"] = main_loss.detach().item()
            dict_loss["train/lagrangian_weight"] = main_weight
            dict_loss["train/branch_offdiag"] = 1.0
            dict_loss["train/branch_diag"] = 0.0
            dict_loss["train/time_t"] = t.detach().mean().item()
            dict_loss["train/time_s"] = s.detach().mean().item()

            self.acc_rate.append(1)
            self.reject_rate.append(0)

        # ------------------------------------------------------------------
        # Branch B: diagonal flow-matching only.
        #
        # No additional v_{t,0}. The same v_{t,t} is:
        #   1. matched to dI_t/dt;
        #   2. extended to t=0 to build x_pred for auxiliary losses.
        # ------------------------------------------------------------------
        else:
            branch = "diag"

            s = t.clone().detach()  # Not used in this branch, but keep same shape for convenience.
            F_theta_selected, _ = self.model_velocity_wrapper(
                x=x_t,
                y=y_t,
                start=t,
                end=t,
                mode="train",
            )

            if hasattr(self.scheduler, "get_velocity"):
                dI_dt = self.scheduler.get_velocity(
                    timesteps=t,
                    x_start=batch.detach(),
                    noise=noise,
                )
            else:
                # Fallback for the convention t=0 data, t=1 noise.
                x_data = batch.detach()
                x_noise = noise.detach() * self.sigma_data
                dI_dt = x_noise - x_data

            main_loss = self.criterion_mse(F_theta_selected, dI_dt)

            # Before offdiag starts, this is the only main loss.
            # After offdiag starts, this branch is sampled 75% of the time.
            main_weight = scalar_weight_after_start(
                diag_weight_cfg,
                start_step=0,
                schedule=False,
            )

            loss = loss + main_weight * main_loss

            # Use the same v_{t,t} that entered the diagonal branch.
            # x_pred = flow_step(
            #     state=x_t,
            #     velocity=F_theta_selected,
            #     start=t,
            #     end=zero,
            #     clamp=True,
            # )

            x_pred_raw = flow_step(
                state=x_t,
                velocity=F_theta_selected,
                start=t,
                end=zero,
                clamp=False,
            )

            x_pred = x_pred_raw.clamp(-1.0, 1.0)

            dict_loss["train/diagonal_fm_loss"] = main_loss.detach().item()
            dict_loss["train/lagrangian_diag_weight"] = main_weight
            dict_loss["train/branch_offdiag"] = 0.0
            dict_loss["train/branch_diag"] = 1.0
            dict_loss["train/time_t"] = t.detach().mean().item()

            self.acc_rate.append(0)
            self.reject_rate.append(1)

        dict_loss["train/main_loss"] = main_loss.detach().item()
        dict_loss["train/main_weighted_loss"] = (main_weight * main_loss).detach().item()
        dict_loss["train/branch"] = 1.0 if branch == "offdiag" else 0.0

        # ------------------------------------------------------------------
        # Auxiliary losses.
        #
        # These are computed only when active, and always on the selected
        # branch prediction x_pred. Therefore they backpropagate through:
        #
        #   diagonal branch:    x_pred = x_t + (0-t) v_{t,t}
        #   offdiag branch:    x_pred = x_t + (0-t) v_{t,s}
        # ------------------------------------------------------------------

        contrast_weight = scalar_weight_after_start(
            self.cfg.train.get("contrast_weight", 0.0),
            self.cfg.train.get("steps_contrast", 0),
            schedule=True,
        )

        contrast_weight *= self.gating_time(s).item()  # Disable Contrast loss when s is far from 0.

        if contrast_weight > 0.0:
            contrast_loss = excessive_contrast_loss(
                pred=x_pred_raw,
                target=batch,
                kernel_sizes=(16, 32, 64),
                margin=float(self.cfg.train.get("contrast_margin", 0.05)),
                std_floor=float(self.cfg.train.get("contrast_std_floor", 0.02)),
            )

            loss = loss + contrast_weight * contrast_loss
            dict_loss["contrast_loss"] = contrast_loss.detach().item()
            dict_loss["train/contrast_weight"] = contrast_weight

        # MSE reconstruction
        mse_weight = scalar_weight_after_start(
            self.cfg.train.get("mse_weight", 0.0),
            self.cfg.train.get("steps_mse", 0),
            schedule=True,
        )
        mse_weight *= self.gating_time(s).item()  # Disable MSE when s is far from 0.

        if mse_weight > 0.0:
            mse_loss = self.criterion_mse(x_pred, batch)
            loss = loss + mse_weight * mse_loss
            dict_loss["mse_loss"] = mse_loss.detach().item()
            dict_loss["train/mse_weight"] = mse_weight
            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({"train/mse_weight": mse_weight})

        # DINO / generic feature reconstruction loss on x_pred.
        # This replaces the old use of RAM internal `feats`, so the loss
        # backpropagates through the selected x_pred.
        feats_weight = scalar_weight_after_start(
            self.cfg.train.get("feats_weight", 0.0),
            self.cfg.train.get("steps_feats", 0),
            schedule=True,
        )
        if feats_weight > 0.0:
            with torch.no_grad():
                true_feats = self.feature_extractor(batch.detach())

            pred_feats = self.feature_extractor(x_pred)
            feats_loss = 1.0 - F.cosine_similarity(true_feats, pred_feats, dim=-1)
            feats_loss = feats_loss.mean()

            feats_weight *= self.gating_time(s).item()  # Disable DINO when s is far from 0.

            loss = loss + feats_weight * feats_loss
            dict_loss["cosine_similarity_loss"] = feats_loss.detach().item()
            dict_loss["train/feats_weight"] = feats_weight

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({"train/feats_weight": feats_weight})

        # IJEPA feature loss, if active.
        ijepa_weight = scalar_weight_after_start(
            self.cfg.train.get("ijepa_feats_weight", 0.0),
            self.cfg.train.get("steps_ijepa_feats", 0),
            schedule=True,
        )
        if self.cfg.train.get("used_ijepa_feats_loss", False) and ijepa_weight > 0.0:
            with torch.no_grad():
                ijepa_true_feats = self.ijepa_feature_extractor(batch.detach())

            # Do NOT put this in no_grad: we want gradients through x_pred.
            ijepa_pred_feats = self.ijepa_feature_extractor(x_pred)
            ijepa_loss = self.criterion_l1(ijepa_true_feats, ijepa_pred_feats).mean()

            loss = loss + ijepa_weight * ijepa_loss
            dict_loss["ijepa_l1_loss"] = ijepa_loss.detach().item()
            dict_loss["train/ijepa_feats_weight"] = ijepa_weight

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({"train/ijepa_feats_weight": ijepa_weight})

        # LPIPS reconstruction
        if not self.cfg.train.get("used_ijepa_feats_loss", False):
            lpips_weight = scalar_weight_after_start(
                self.cfg.train.get("lpips_weight", 0.0),
                self.cfg.train.get("steps_lpips", 0),
                schedule=True,
            )
            lpips_weight *= self.gating_time(s).item()  # Disable LPIPS when s is far from 0.
            if lpips_weight > 0.0:
                lpips_loss = self.criterion_lpips(
                    x_pred.add(1).div(2),
                    batch.add(1).div(2),
                ).mean()

                loss = loss + lpips_weight * lpips_loss
                dict_loss["lpips_loss"] = lpips_loss.detach().item()
                dict_loss["train/lpips_weight"] = lpips_weight

                if self.used_wandb and is_main_process():
                    self._buffer_wandb_log({"train/lpips_weight": lpips_weight})

        # SSIM reconstruction
        ssim_weight = scalar_weight_after_start(
            self.cfg.train.get("ssim_weight", 0.0),
            self.cfg.train.get("steps_ssim", 0),
            schedule=True,
        )
        ssim_weight *= self.gating_time(s).item()

        if ssim_weight > 0.0:
            current_ssim_loss = ssim_loss(
                pred=x_pred,
                target=batch,
                window_size=int(
                    self.cfg.train.get("ssim_window_size", 11)
                ),
                sigma=float(
                    self.cfg.train.get("ssim_sigma", 1.5)
                ),
                data_range=1.0,
            )

            loss = loss + ssim_weight * current_ssim_loss

            dict_loss["ssim_loss"] = current_ssim_loss.detach().item()
            dict_loss["ssim"] = 1.0 - current_ssim_loss.detach().item()
            dict_loss["train/ssim_weight"] = ssim_weight

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({
                    "train/ssim_weight": ssim_weight,
                })

        # Per-channel norm reconstruction loss
        channel_norm_weight = scalar_weight_after_start(
            self.cfg.train.get("channel_norm_weight", 0.0),
            self.cfg.train.get("steps_channel_norm", 0),
            schedule=True,
        )

        channel_norm_weight *= self.gating_time(s).item()

        if channel_norm_weight > 0.0:
            current_channel_norm_loss = channel_norm_loss(
                pred=x_pred,
                target=batch,
                eps=float(
                    self.cfg.train.get("channel_norm_eps", 1e-6)
                ),
                one_sided=bool(
                    self.cfg.train.get("channel_norm_one_sided", False)
                ),
            )

            loss = loss + channel_norm_weight * current_channel_norm_loss

            dict_loss["channel_norm_loss"] = (
                current_channel_norm_loss.detach().item()
            )
            dict_loss["train/channel_norm_weight"] = channel_norm_weight

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({
                    "train/channel_norm_weight": channel_norm_weight,
                })

        # L1 reconstruction
        l1_weight = scalar_weight_after_start(
            self.cfg.train.get("l1_weight", 0.0),
            self.cfg.train.get("steps_l1", 0),
            schedule=True,
        )
        l1_weight *= self.gating_time(s).item()  # Disable L1 when s is far from 0.
        if l1_weight > 0.0:
            l1_loss = self.criterion_l1(
                x_pred.add(1).div(2),
                batch.add(1).div(2),
            ).mean()

            loss = loss + l1_weight * l1_loss
            dict_loss["l1_loss"] = l1_loss.detach().item()
            dict_loss["train/l1_weight"] = l1_weight

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({"train/l1_weight": l1_weight})

        # Generator adversarial loss
        disc_weight_cfg = float(self.cfg.train.get("disc_weight", 0.0))
        gen_disc_start = int(
            self.cfg.train.get(
                "gen_disc_step_start",
                self.cfg.train.get("disc_step_start", 0),
            )
        )

        gen_disc_weight = 0.0
        if disc_weight_cfg > 0.0 and count_steps >= gen_disc_start:
            gen_disc_weight = self.curriculum_weight_schedule(
                count_steps,
                gen_disc_start,
                disc_weight_cfg,
            )
            gen_disc_weight = float(gen_disc_weight.detach().cpu().item()) if torch.is_tensor(gen_disc_weight) else float(gen_disc_weight)
            gen_disc_weight *= self.gating_time(s).item()

        if gen_disc_weight > 0.0:
            real_label = torch.ones(x_pred.shape[0], 1, device=self.device)
            adv_loss = self.losses.generator_loss(
                fake=x_pred,
                y=y,
                real_label=real_label,
            )

            loss = loss + gen_disc_weight * adv_loss
            dict_loss["cram_adv_loss"] = adv_loss.detach().item()
            dict_loss["train/gen_disc_weight"] = gen_disc_weight

        dict_loss["train/lagrangian_total_loss"] = loss.detach().item()

        return loss, x_pred, dict_loss, F_theta_selected, logvar

    def train_discriminator_step(
        self, 
        x_est: torch.Tensor, 
        batch: torch.Tensor, 
        y: torch.Tensor, 
        count_steps: int
    ) -> dict:
        """
        Discriminator training step.
        
        Args:
            x_est: Generated/estimated images
            batch: Real images
            count_steps: Current step count
        
        Returns:
            Discriminator loss value for logging
        """
        disc_losses = {}
        # Early return if discriminator training hasn't started
        if count_steps <= self.cfg.train.disc_step_start:
            return defaultdict(lambda:0.0)
        
        # Detach fake images
        fake = x_est.detach()
        real_label = torch.ones((fake.shape[0],1)).to(self.device)
        fake_label = torch.zeros((fake.shape[0],1)).to(self.device)
       
        # Calculate adversarial loss
        # disc_weight = self.disc_weight_schedule(count_steps)
        disc_weight = self.curriculum_weight_schedule(
            count_steps, 
            self.cfg.train.steps_disc, 
            self.cfg.train.disc_weight
        )
        d_loss = self.losses.discriminator_loss(
                        real=batch, 
                        fake=fake, 
                        y=y, 
                        real_label=real_label, 
                        fake_label=fake_label
                    )
        disc_loss = disc_weight * d_loss
        disc_losses["disc_loss"] = d_loss.detach().item()
        
        # Add gradient penalty
        if self.cfg.train.gp_weight > 0:
            gp_loss = self.losses.gradient_penalty(real=batch, fake=fake, y=y)
            disc_loss += self.cfg.train.gp_weight * gp_loss
            disc_losses["gp_loss"] = gp_loss.detach().item()
        
        # Scale for gradient accumulation and backward
        scaled_loss = disc_loss / self.cfg.train.acc_step
        scaled_loss.backward()
        if self.cfg.train.used_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(),max_norm=self.cfg.train.max_norm)
        
        # Optimizer step with gradient accumulation
        if count_steps % self.cfg.train.acc_step == 0:
            self.optimizer_disc.step()
            self.optimizer_disc.zero_grad(set_to_none=True)
        disc_losses["total_disc_loss"] = scaled_loss.detach().item()
        return disc_losses

    def consistency_loss(
        self,
        batch: torch.Tensor,
        y: torch.Tensor,
        y_t: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        count_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Deprecated legacy entry point.

        The SI implementation intentionally uses Lagrangian_loss as the single
        training objective. Keeping this method as a hard error avoids silently
        falling back to the old TrigFlow/discrete-CM code path.
        """
        raise NotImplementedError("Use Lagrangian_loss / train_ram_step for SI-LSD training.")

    def train_ram_step(
        self,
        batch: torch.Tensor,
        y: torch.Tensor,
        y_t: torch.Tensor,
        x_t: torch.Tensor,
        t: Union[torch.Tensor, float, int],
        count_steps: int,
        noise: torch.Tensor,
        noise_y: torch.Tensor,
    ) -> float:
        """RAM / flow-map training step."""
        Ax = y
        cram_loss, x_pred, dict_losses, F_theta, logvar = self.Lagrangian_loss(
            batch=batch,
            Ax=Ax,
            y_t=y_t,
            y=y,
            x_t=x_t,
            t=t,
            noise=noise,
            noise_y=noise_y,
            count_steps=count_steps,
        )

        loss_value = cram_loss.detach().item()
        cram_loss = cram_loss / self.cfg.train.acc_step
        cram_loss.backward()

        if self.cfg.data.number_sample_per_epoch > 1000:
            layer_grad_norms = {}
        else:
            layer_grad_norms = self._compute_layer_grad_norms(self._model_core().ram)

        if hasattr(self, "ema_model") and (count_steps > int(CM_START_STEP / 2)) and count_steps % UPDATE_STEPS == 0:
            self.ema_model.on_epoch_end(self.model)

        if self.cfg.train.used_gradient_clipping:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.cfg.train.max_norm)
            grad_norm = grad_norm.detach().item() if torch.is_tensor(grad_norm) else float(grad_norm)
        else:
            grad_norm = self._compute_total_grad_norm(self._model_core().ram)

        if count_steps % self.cfg.train.acc_step == 0:
            self.optimizer_cram.step()
            self.optimizer_cram.zero_grad(set_to_none=True)

        return loss_value, x_pred, dict_losses, F_theta, grad_norm, x_t, layer_grad_norms, logvar

    def one_epoch_train(self, count_steps: int = 0):
        """
        One epoch with SI convention:
            x_t = (1-t) x_data + t x_noise,
            y_t = a_y(t) y_data + b_y(t) eps_y.
        """
        self.model.train()
        self.discriminator.train()

        model_loss = 0.0
        disc_loss = 0.0
        epoch_loss = 0.0
        count_im = 0
        num_batches = 0

        self.optimizer_cram.zero_grad(set_to_none=True)
        self.optimizer_disc.zero_grad(set_to_none=True)

        last_x_pred = last_F_theta = last_noise = last_t = last_x_t = None
        last_logvar = None

        for idx, (batch, label) in enumerate(self.trainloader):
            logs = {}
            start_time = time.time()
            count_steps += 1
            num_batches += 1

            batch = batch.to(self.device, non_blocking=True)
            count_im += batch.shape[0]

            # In general_config mode, sample the physics/noise level for this
            # batch and rebuild dphys + StackedJointPhysics accordingly.
            self._prepare_batch_physics(mode="train")

            # No fixed measurement noise is sampled here. The conditioning path is
            # built directly from the noiseless forward measurement:
            #     y_t = a(t) A(x) + b(t) eps_y.
            Ax = self.dphys.A(batch)
            y = Ax

            # SI time and fixed path noises.
            t = self.scheduler.sample_timestep(x_shape=batch.shape).to(self.device).float()
            noise = torch.randn_like(batch.detach())
            noise_y = torch.randn_like(Ax.detach())

            x_t, _ = self.scheduler.sample_xt(
                x_start=batch.detach(),
                timestep=t,
                noise=noise,
            )
            y_t = self.scheduler.sample_yt(
                Ax=Ax.detach(),
                timestep=t,
                noise_y=noise_y,
                mode="train",
            )

            loss_value, x_pred, dict_losses, F_theta, grad_norm, x_t, layer_grad_norms, logvar = self.train_ram_step(
                batch=batch,
                y=y,
                y_t=y_t,
                x_t=x_t,
                t=t,
                count_steps=count_steps,
                noise=noise,
                noise_y=noise_y,
            )
            model_loss += float(loss_value)

            if self.cfg.train.get("disc_weight", 0.0) > 0:
                y_dagger = self.dphys.A_adjoint(y)
                disc_losses = self.train_discriminator_step(
                    x_est=x_pred,
                    batch=batch,
                    y=y_dagger,
                    count_steps=count_steps,
                )
            else:
                disc_losses = {"disc_loss": 0.0, "total_disc_loss": 0.0}

            disc_loss += float(disc_losses.get("total_disc_loss", 0.0))

            logs.update(dict_losses)
            logs.update(disc_losses)
            logs.update(self._problem_log_dict())
            logs["grad_norm_cram"] = grad_norm
            logs["logvar"] = logvar.detach().mean().item() if logvar is not None else 0.0
            
            logs.update(layer_grad_norms)

            step_total = float(loss_value) + float(disc_losses.get("total_disc_loss", 0.0))
            epoch_loss += step_total

            with torch.no_grad():
                metrics = self.metrics_evaluator.run(
                    im1=x_pred.detach(), im2=batch.detach(),
                    compute_lpips=self._log_lpips_metric(),
                )
            logs.update(metrics)

            if self.used_wandb and is_main_process():
                self._buffer_wandb_log(logs)
            if is_main_process():
                self.traininglogger.on_batch_end(count_steps=count_steps, idx=idx, logs=logs)

            if self.used_wandb and is_main_process() and count_steps % self.wandb_log_interval == 0:
                import wandb
                clean_wandb_file()
                wandb.log({
                    "train/xt": [wandb.Image(inv_im_transform(x_t[0].detach().cpu()), caption="xt")],
                    "train/yt": [wandb.Image(inv_im_transform(y_t[0].detach().cpu()), caption="yt")],
                    "train/x_pred": [wandb.Image(inv_im_transform(x_pred[0].detach().cpu()), caption="x_pred")],
                    "train/F_theta": [wandb.Image(inv_im_transform(F_theta[0].detach().cpu()), caption="F_theta")],
                    "train/x_clean": [wandb.Image(inv_im_transform(batch[0].detach().cpu()), caption="x_clean")],
                    "train/y": [wandb.Image(inv_im_transform(y[0].detach().cpu()), caption=f"y ({self.phys_name})")],
                }, step=count_steps)

            allocated_gb, reserved_gb, max_allocated_gb = print_gpu_memory() if torch.cuda.is_available() else (0.0, 0.0, 0.0)
            if self.used_wandb and is_main_process():
                self._buffer_wandb_log({"Allocated": allocated_gb, "Reserved": reserved_gb, "MaxAllocated": max_allocated_gb})
                if count_steps % self.wandb_log_interval == 0:
                    self._flush_wandb_log(step=count_steps)

            last_x_pred = x_pred.detach()
            last_F_theta = F_theta.detach()
            last_noise = noise.detach()
            last_t = t.detach()
            last_x_t = x_t.detach()
            last_logvar = logvar

        if self.used_wandb and is_main_process():
            self._flush_wandb_log(step=count_steps)

        denom = max(num_batches, 1)
        out_dict = {
            "x_pred": last_x_pred,
            "F_theta": last_F_theta,
            "noise": last_noise,
            "t": last_t,
            "epoch_loss": epoch_loss / denom,
            "disc_loss": disc_loss / denom,
            "model_loss": model_loss / denom,
            "x_t": last_x_t,
            "logvar": last_logvar.detach().mean().item() if last_logvar is not None else 0.0,
        }
        return out_dict, count_steps

    def one_epoch_eval(self):
        self.model.eval()

        # Deterministic evaluation physics.  For general_config training this
        # defaults to the first configured problem, or cfg.eval_problem if set.
        self._prepare_batch_physics(mode="eval")
        eval_out = {"psnr": 0.0, "lpips": 0.0 if self._log_lpips_metric() else float("inf")}

        with torch.no_grad():
            for idx, (batch, label) in enumerate(self.testloader):
                if idx == self.cfg.train.num_eval_batches:
                    break

                batch = batch.to(self.device)
                y = self.dphys.A(batch)

                # Start from pure image noise: t = 1.
                x = torch.randn_like(batch) * self.sigma_data
                noise_y = torch.randn_like(y)

                progress_img = []
                progress_img_xt = []

                # ----------------------------------------------------------
                # Explicit SI sampling grid:
                #   t = 1 -> ... -> 0
                #
                # If num_sample = 1:
                #   source_times = [1]
                #   next_times   = [0]
                #
                # Therefore x_pred is always computed at least once.
                # ----------------------------------------------------------
                num_steps = int(self.cfg.diffusion.get("num_sample", 3))
                num_steps = max(num_steps, 1)

                time_grid = torch.linspace(
                    0.97,
                    0.0,
                    num_steps + 1,
                    device=self.device,
                    dtype=batch.dtype,
                )

                source_times = time_grid[:-1]
                next_times = time_grid[1:]

                x_pred = None
                F_theta = None

                for k, (t_scalar, next_t_scalar) in enumerate(zip(source_times, next_times)):
                    timestep = torch.full(
                        (batch.shape[0], 1, 1, 1),
                        float(t_scalar.item()),
                        device=self.device,
                        dtype=batch.dtype,
                    )

                    end_timestep = torch.zeros_like(timestep)

                    y_t = self.scheduler.sample_yt(
                        Ax=y,
                        timestep=timestep,
                        noise_y=noise_y,
                        mode="train",
                    )

                    F_theta, _ = self.model_velocity_wrapper(
                        x=x,
                        y=y_t,
                        start=timestep,
                        end=end_timestep,
                        mode="eval",
                    )

                    # One-step prediction to clean endpoint t = 0.
                    x_pred = self.integrate_velocity(
                        state=x,
                        F_theta=F_theta,
                        start=timestep,
                        end=end_timestep,
                        style="euler",
                        clamp=True,
                    )

                    # If doing multiple steps, re-noise the current clean prediction
                    # to the next source time. This matches the current "predict clean,
                    # then re-corrupt" sampling logic.
                    if k < num_steps - 1:
                        next_timestep = torch.full(
                            (batch.shape[0], 1, 1, 1),
                            float(next_t_scalar.item()),
                            device=self.device,
                            dtype=batch.dtype,
                        )

                        noise = torch.randn_like(batch)

                        x, _ = self.scheduler.sample_xt(
                            x_start=x_pred.detach(),
                            timestep=next_timestep,
                            noise=noise,
                        )
                    else:
                        x = x_pred.clone()

                    if self.cfg.logs.save_progressive:
                        x_show_xt = inv_im_transform(x).squeeze().detach().cpu().numpy()
                        x_show_xt = np.squeeze(x_show_xt)

                        x_show_pred = inv_im_transform(x_pred).squeeze().detach().cpu().numpy()
                        x_show_pred = np.squeeze(x_show_pred)

                        if x_show_pred.ndim == 3:
                            x_show_pred = np.transpose(x_show_pred, (1, 2, 0))
                        if x_show_xt.ndim == 3:
                            x_show_xt = np.transpose(x_show_xt, (1, 2, 0))

                        progress_img_xt.append(x_show_xt)
                        progress_img.append(x_show_pred)

                # Safety check. This should never trigger now.
                if x_pred is None:
                    raise RuntimeError(
                        "Evaluation produced no x_pred. Check cfg.diffusion.num_sample; "
                        "it must be >= 1."
                    )

                if self.used_wandb and is_main_process():
                    import wandb
                    clean_wandb_file()

                    wandb.log({
                        "val/x_pred": [
                            wandb.Image(
                                inv_im_transform(x_pred[0].detach().cpu()),
                                caption="x_pred",
                            )
                        ],
                        "val/F_theta": [
                            wandb.Image(
                                inv_im_transform(F_theta[0].detach().cpu()),
                                caption="F_theta",
                            )
                        ],
                        "val/x_clean": [
                            wandb.Image(
                                inv_im_transform(batch[0].detach().cpu()),
                                caption="x_clean",
                            )
                        ],
                        "val/y": [
                            wandb.Image(
                                inv_im_transform(y[0].detach().cpu()),
                                caption=f"y ({self.phys_name})",
                            )
                        ],
                    })

                if self.cfg.logs.save_progressive and len(progress_img_xt) > 0:
                    im_total_xt = cv2.hconcat(progress_img_xt)
                    im_total_pred = cv2.hconcat(progress_img)

                    if self.used_wandb and is_main_process():
                        import wandb
                        wandb.log({
                            "progressive_xt": [
                                wandb.Image(im_total_xt, caption="x_t")
                            ],
                            "progressive_pred": [
                                wandb.Image(im_total_pred, caption="x_pred")
                            ],
                        })

                eval_out = self.metrics_evaluator.run(
                    batch, x_pred, min_pix=-1,
                    compute_lpips=self._log_lpips_metric(),
                )

                if is_main_process():
                    self.traininglogger.on_eval_end(idx=idx, logs=eval_out)

        # No LPIPS key is logged for CT. Infinity keeps the existing distributed
        # reduction valid and prevents saving a bogus BestLPIPS checkpoint.
        return eval_out["psnr"], eval_out.get("lpips", float("inf"))

    def _log_lpips_metric(self):
        # Check the active operator, including when a problem bank switches tasks.
        return str(self.cfg.problems.get("name", "")).lower() not in {"ct", "tomography"}

    def train(self, epochs:int=1000):
        r"""
        Docstring for train

        :param epochs: Description
        :type epochs: int
        """
        if is_main_process():
            self.traininglogger.info("*"*50)
            self.traininglogger.info("\t Training start ...")
            self.traininglogger.info("*"*50)

        resumed_best_psnr = 0.0
        if self.cfg.train.resume:
            self.traininglogger.info("Resuming training from checkpoint...")
            self.model, discriminator, optimizer_cram, optimizer_disc, resumed_epoch, resumed_count_steps, resumed_best_psnr, resumed_best_lpips = self.load_save_model.load_model(
                model=self.model, 
                mode="train", 
                optimizer1=self.optimizer_cram,
                optimizer2=self.optimizer_disc,
                discriminator=self.discriminator,
            )
            self.count_steps = resumed_count_steps
            self.epoch_resumed = resumed_epoch
            self.optimizer_cram = optimizer_cram if optimizer_cram is not None else self.optimizer_cram
            self.optimizer_disc = optimizer_disc if optimizer_disc is not None else self.optimizer_disc
            self.discriminator = discriminator if discriminator is not None else self.discriminator

            if is_main_process():
                self.traininglogger.info("Resumed checkpoints loaded and ready for training.")
        
            best_psnr = resumed_best_psnr
            #best_lpips = resumed_best_lpips
            best_lpips = float("inf")
        else:
            best_psnr = 0
            best_lpips = 1
        resumed_epoch=self.epoch_resumed
        count_steps=self.count_steps
        
        # epochs
        if epochs is None:
            epochs = self.cfg.train.get("epochs", 1000)

        self.traininglogger.info(f"Resumed epoch: {resumed_epoch}, Resumed count steps: {count_steps}")

        # epochs
        if epochs is None:
            try:
                epochs = self.cfg.train.epochs
            except:
                epochs = 1000

        for epoch in range(resumed_epoch, epochs):
            # set epcoh for sample if distributed training is activate
            if self.cfg.setup.distributed and hasattr(self.trainloader.sampler, "set_epoch"):
                self.trainloader.sampler.set_epoch(epoch)

            # set models to the training mode
            self.model.train()
            self.discriminator.train()

            # logger
            if is_main_process():
                self.traininglogger.on_epoch_start(epoch=epoch)
            
            # one epoch training 
            out, count_steps = self.one_epoch_train(count_steps=count_steps)

            # monitor epoch training 
            logs = {
                "Epoch_loss": out["epoch_loss"], 
                "disc_loss": out["disc_loss"], 
                "model_loss":out["model_loss"] 
            }
            if is_main_process():
                self.traininglogger.on_epoch_end(epoch=epoch, logs=logs)

            # EMA 
            if hasattr(self, "ema_model"):
                self.ema_model.on_epoch_end(self.model)

            # save checkpoint
            if is_main_process() and epoch % self.cfg.train.interval_epoch_save == 0:
                args = {
                    "Epoch_loss":out["epoch_loss"], 
                    "epoch":epoch, 
                    "step_counts":count_steps, 
                    "disc_loss": out["disc_loss"], 
                    "model_loss":out["model_loss"] 
                }
                # save model, optimizer and discriminator states, and also save ema model if exists
                self.load_save_model.save_model(
                    model=self.model, 
                    optimizer1=self.optimizer_cram, 
                    optimizer2=self.optimizer_disc,
                    discriminator=self.discriminator,
                    ema_model = self.ema_model.ema_model,
                    args=args, 
                    best_psnr=False,
                    best_lpips=False,
                    last_ckpt=True,
                    ema = True
                )
            
            # empty cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # one epoch evaluation
            if epoch % self.cfg.train.interval_epoch_eval == 0 and self.cfg.train.validation:
                logging.info("**"*50)
                logging.info(f"\nValidation started ...\n")
                psnr,lpips_val = self.one_epoch_eval()
                psnr = float(psnr)
                lpips_val = float(lpips_val)
                if self.cfg.setup.distributed:
                    metrics = torch.tensor([psnr, lpips_val], device=self.device, dtype=torch.float32)
                    torch.distributed.all_reduce(metrics, op=torch.distributed.ReduceOp.SUM)
                    metrics = metrics / self.cfg.setup.world_size
                    psnr, lpips_val = metrics.tolist()
                logging.info(f"Validation End\n")
                logging.info("**"*50)
                if psnr > best_psnr:
                    best_psnr = psnr
                    args = {"best_psnr":best_psnr, "epoch":epoch, "step_counts":count_steps}
                    if is_main_process():
                        self.load_save_model.save_model(
                            model=self.model, 
                            optimizer1=self.optimizer_cram, 
                            optimizer2=self.optimizer_disc,
                            discriminator=self.discriminator,
                            args=args, 
                            best_psnr=True,
                            best_lpips=False
                        )
                if lpips_val < best_lpips:
                    best_lpips = lpips_val
                    args = {"best_lpips":best_lpips, "epoch":epoch, "step_counts":count_steps}
                    if is_main_process():
                        self.load_save_model.save_model(
                            model=self.model, 
                            optimizer1=self.optimizer_cram, 
                            optimizer2=self.optimizer_disc,
                            discriminator=self.discriminator,
                            args=args, 
                            best_lpips=True,
                            best_psnr=False
                        )
        logging.info("*"*50)
        logging.info("\tTraining End.")
        logging.info("*"*50)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        
