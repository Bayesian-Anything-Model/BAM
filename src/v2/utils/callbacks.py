import torch 
import torch.nn as nn 
import logging
import time
import os
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Any, List
from datetime import datetime
from src.v2.utils.distributed_system import is_main_process


def unwrap_module(module: nn.Module) -> nn.Module:
    return module.module if hasattr(module, "module") else module

# -- training log 
class TrainingLogger:
    def __init__(self, log_interval:int=100, used_wandb:bool=False, save_path:str=None, log_name:str=None):
        self.log_interval= log_interval
        self.training_logs = []
        self.used_wandb = used_wandb
        self.is_main = is_main_process()

        if not self.is_main:
            return

        os.makedirs(save_path, exist_ok=True)
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)

        # Now configure your clean logging
        formatted_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_name = f"{log_name}_{formatted_time}"
        logging.basicConfig(
            filename=os.path.join(save_path, f"{log_name}.log"),
            level=logging.INFO,
            format="%(message)s",
            force=True)

        # Add console output if needed
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter('%(message)s'))
        logging.root.addHandler(console)

    def on_epoch_start(self, epoch, log:dict=None):
        if not self.is_main:
            return
        self.epoch_start_time = time.time()
        logging.info(f"Epoch {epoch+1} starting.")

    def on_epoch_end(self, epoch:int, logs:dict=None):
        if not self.is_main:
            return
        elapsed_time = time.time() - self.epoch_start_time
        logging.info(f"Epoch {epoch + 1} finished in {elapsed_time:.2f} second.")
        logs["epoch_time"] = elapsed_time
        self.training_logs.append(logs)
        
    def on_batch_end(self, count_steps, idx:int=1, logs:dict=None):
        if is_main_process() and count_steps % self.log_interval == 0:
            log_msg = "\t|\t".join([f"{k} = {v}" if isinstance(v, int) else f"{k} = {v:.4f}" for k,v in logs.items()])
            log_msg = f"Batch: {idx+1} ==>>\t" + log_msg
            logging.info(log_msg)

    def on_eval_end(self, idx:int=0, logs:dict=None):
        if is_main_process():
            log_msg = "\t|\t".join([f"{k} = {v}" if isinstance(v, int) else f"{k} = {v:.4f}" for k,v in logs.items()])
            log_msg = f"Batch: {idx+1} ==>>\t" + log_msg
            logging.info(log_msg)
        if self.used_wandb and is_main_process():
            import wandb
            ls = {}
            for k,v in logs.items():
                ls[f"{k}_val"] = v
            wandb.log(ls)
    # 
    def info(self, message:str):
        if self.is_main:
            logging.info(message)

# Exponential Moving average.
class EMACallbackModule:
    def __init__(self, model:nn.Module, ema_decay:float=0.999):
        self.ema_decay = ema_decay
        for _, params in model.named_parameters():
            params.requires_grad_(False)
        self.ema_model = model

    def on_epoch_end(self, current_model:nn.Module):
        current_model = unwrap_module(current_model)
        ema_model = unwrap_module(self.ema_model)
        with torch.no_grad():
            for (ema_p, current_p) in zip(ema_model.parameters(), current_model.parameters()):
                ema_p.mul_(self.ema_decay).add_(current_p, alpha=1-self.ema_decay)
    def init(self, model:nn.Module):
        model = unwrap_module(model)
        ema_model = unwrap_module(self.ema_model)
        with torch.no_grad():
            for (ema_p, current_p) in zip(ema_model.parameters(), model.parameters()):
                ema_p.copy_(current_p)
            logging.info("EMA parameters successfully resumed!!")

class SaveLoadModel:
    def __init__(self, cfg, device:torch.device="cpu"):
        self.cfg=cfg
        self.device = device

    def filtered_state_dict(self, model:nn.Module):
        model = unwrap_module(model)
        trainable = {k for k,v in model.named_parameters() if v.requires_grad}
        return {k:v for k,v in model.state_dict().items() if k in trainable}
    
    def set_requires_grad(self):
        """_summary_"""
        # Determine requires_grad based on mode
        if not hasattr(self, "mode"):
            raise ValueError("You haven't defined the mode. To load model, you need to define the mode (train or inference).")
        if "train" in self.mode.lower():
            requires_grad=True
            disc = True
        elif "eval" in self.mode.lower() or "inf" in self.mode.lower() or "test" in self.mode.lower():
            requires_grad=False
            disc = False
        else:
            raise ValueError(f"The mode {self.mode} of the model is unknown. Try different mode: 'eval', 'train' or 'inference'. Thank you!!")
        
        # Set requires_grad for the model parameters
        for p in self.model.parameters():
            p.requires_grad_(requires_grad)
        if self.discriminator is not None and disc:
            for p in self.discriminator.parameters():
                p.requires_grad_(requires_grad)


    def get_ckpt_path(self,*, status:str="save"):
        if not hasattr(self, "cfg"):
            raise ValueError("You havent defined the config. To load model, you need to pass the config in advanced.")
        cfg = self.cfg

        root = os.path.join(cfg.setup.root, f"bam_checkpoints_{self.cfg.data.im_size}", self.cfg.setup.version)
        problem_name = self.cfg.problems.name
        if "save" in status:
            date = cfg.setup.save_date
            if problem_name == "deblurring":
                kernel_name = self.cfg.problems.kernel_name
                root = os.path.join(root,f"sigma_y_{self.cfg.noise.sigma_y}", date, f"{problem_name}_{kernel_name}")
            elif "super_resolution" in problem_name:
                downscaling_factor = self.cfg.problems.downscaling_factor
                root = os.path.join(root,f"sigma_y_{self.cfg.noise.sigma_y}", date, f"{problem_name}{downscaling_factor}")
            else:
                root = os.path.join(root, date, f"{problem_name}")
            os.makedirs(root, exist_ok=True)
        elif "load" in status:
            date = cfg.setup.resumed_date        
            if date is not None:
                if problem_name == "deblurring": # and self.cfg.setup.version == "cram_trigo_repa_dino":
                    kernel_name = self.cfg.problems.kernel_name
                    root = os.path.join(root,f"sigma_y_{self.cfg.noise.sigma_y}", date, f"{problem_name}_{kernel_name}")
                else:
                    root = os.path.join(root, date, f"{problem_name}")
            else:
                raise ValueError("Without the date, I can access or save your checkpoint. Please, make sure you privided the right the config file.")
        else:
            raise NotImplementedError(f"Status {status} not implemented yet. please, choose one of these: 'save' or 'load'")
        
        return root

    def save_model(
        self, 
        model: Union[nn.Module,List[nn.Module]],
        *, 
        optimizer1: Optional[torch.optim.Optimizer] = None, 
        optimizer2: Optional[torch.optim.Optimizer] = None, 
        discriminator: Optional[nn.Module] = None,
        args: Optional[Dict[str, Any]] = None, 
        ema: bool = False,
        ema_model:Optional[nn.Module] = None,
        best_psnr: Optional[bool] = False,
        best_lpips: Optional[bool] = False,
        last_ckpt: Optional[bool] = False
    ) -> None:  
        """Save model checkpoint with support for EMA and metadata."""
        self.model = model
        # The above code is trying to access the `optimizer` attribute of the `self` object in a
        # Python class or method.
        self.optimizer1 = optimizer1
        self.optimizer2 = optimizer2
        self.discriminator = discriminator

        # Checkpoint dictionary
        ckpt = {
            "epoch": args.get("epoch", 1) ,
            "step_counts": args.get("step_counts", 1),
        }
        ckpt_ema = {}
        # Add date for tracking
        ckpt["timestamp"] = datetime.now().isoformat()
        ckpt_ema["timestamp"] = datetime.now().isoformat()

        # Handle EMA vs regular checkpoint
        if ema:
            if ema_model is None:
                raise ValueError("EMA model not provided")
            ckpt_ema["model_state_dict"] = unwrap_module(ema_model).state_dict()
            ckpt_ema["ema_decay"] = args["ema_decay"] if "ema_decay" in args else 0.999
            ckpt_ema["checkpoint_type"] = "ema"
            ckpt_name_ema = (f"{self.cfg.model.ckpt_name}_{self.cfg.data.im_size}x{self.cfg.data.im_size}_ema.pth")
        
        # Save main model weights
        ckpt["model_state_dict"] = self.filtered_state_dict(model)
        ckpt["disc_name"] = self.cfg.discriminator.name
        if self.discriminator is not None:
            ckpt["disc_state_dict"] = unwrap_module(self.discriminator).state_dict()

        # Save optimizer state if available
        if self.optimizer1 is not None:
            ckpt["optimizer_model_state_dict"] = self.optimizer1.state_dict()
            ckpt["optimizer1_type"] = type(self.optimizer1).__name__
        # Save optimizer state if available
        if self.optimizer2 is not None:
            ckpt["optimizer_disc_state_dict"] = self.optimizer2.state_dict()
            ckpt["optimizer2_type"] = type(self.optimizer2).__name__
        
        # Add additional metadata
        if args is not None:
            for k, v in args.items():
                if k not in ckpt:
                    ckpt[k] = v

        # Add model architecture info
        ckpt["model_architecture"] = unwrap_module(model).__class__.__name__
        ckpt_ema["model_architecture"] = unwrap_module(model).__class__.__name__
        
        # Get name checkpoint accroding to the training setting
        
        ckpt_full_name = None
        if best_psnr:
            ckpt_full_name = (f"{self.cfg.data.im_size}x{self.cfg.data.im_size}_BestPsnr.pth")
        elif best_lpips:
            ckpt_full_name = (f"{self.cfg.data.im_size}x{self.cfg.data.im_size}_BestLPIPS.pth")
        elif last_ckpt:
            ckpt_full_name = (f"{self.cfg.data.im_size}x{self.cfg.data.im_size}.pth")

        ## Save checkpoint   
        if ckpt_full_name is not None:
            ckpt_name = f"{self.cfg.model.ckpt_name}_{ckpt_full_name}"
            root = self.get_ckpt_path(status="save")
            os.makedirs(os.path.dirname(root), exist_ok=True)
            ckpt_path = os.path.join(root, ckpt_name)
            torch.save(ckpt, ckpt_path)
        if ema:
            ckpt_path_ema = os.path.join(root, ckpt_name_ema)
            torch.save(ckpt_ema, ckpt_path_ema)
            
    def load_model(
            self, 
            model: nn.Module, 
            *,
            mode: str, 
            optimizer1: Optional[torch.optim.Optimizer] = None,
            optimizer2: Optional[torch.optim.Optimizer] = None,
            discriminator: Optional[nn.Module] = None, 
            strict: bool = False  
        ):
        """Load model checkpoint with support for training resume or inference."""
        # Normalize mode once
        mode_lower = mode.lower()
        self.mode = mode
        self.model = model
        self.optimizer1 = optimizer1
        self.optimizer2 = optimizer2
        self.discriminator = discriminator

        # Get checkpoint path
        if self.cfg.setup.resumed_ckpt_path is not None:
            root = self.cfg.setup.resumed_ckpt_path
        else:
            root = self.get_ckpt_path(status="load")
        # check if the directory exists, if not, create it (for saving checkpoints later)
        if not os.path.exists(root):
            raise FileNotFoundError(f"Checkpoint directory not found: {root}\nPlease, make sure you provided the right path in the config file or the checkpoint exists.")

        # Determine checkpoint name based on finetuning setting
        if self.cfg.setup.resumed_ckpt_name is not None:
            ckpt_name = self.cfg.setup.resumed_ckpt_name
        else:
            resumed_ckpt_name = self.cfg.model.ckpt_resumed_name
            ckpt_type = self.cfg.setup.ckpt_type
            if ckpt_type == "ema":
                ckpt_name = (f"{resumed_ckpt_name}_{self.cfg.data.im_size}x{self.cfg.data.im_size}_ema.pth")
            elif "bestpsnr" in ckpt_type:
                ckpt_name = (f"{resumed_ckpt_name}_{self.cfg.data.im_size}x{self.cfg.data.im_size}_BestPsnr.pth")
            elif "bestlpips" in ckpt_type:
                ckpt_name = (f"{resumed_ckpt_name}_{self.cfg.data.im_size}x{self.cfg.data.im_size}_BestLPIPS.pth")
            else:
                ckpt_name = (f"{resumed_ckpt_name}_{self.cfg.data.im_size}x{self.cfg.data.im_size}.pth")

        # Get full checkpoint path
        ckpt_path = os.path.join(root, ckpt_name)

        # check if checkpoint exists
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}\nPlease, make sure you provided the right path and name in the config file or the checkpoint exists.")
        
        # training mode
        if "train" in mode_lower:
            return self._load_for_training(ckpt_path=ckpt_path,strict=strict)
        elif "inf" in mode_lower or "eval" in mode_lower or "test" in mode_lower:
            return self._load_for_inference(ckpt_path=ckpt_path,strict=strict)
        else:
            raise ValueError(f"Invalid mode: {mode}. Use 'train', 'inf','eval' or 'test'")

    def _load_compatible_state_dict(
        self,
        module: nn.Module,
        checkpoint_state: Dict[str, torch.Tensor],
        *,
        label: str,
    ):
        """
        Load only checkpoint tensors whose keys and shapes match the current
        module. This is useful when continuing training at a new resolution,
        where a small number of resolution-dependent layers can change shape.
        """
        module = unwrap_module(module)
        current_state = module.state_dict()

        compatible_state = {}
        shape_mismatches = {}
        unexpected_in_checkpoint = []

        for key, value in checkpoint_state.items():
            if key not in current_state:
                unexpected_in_checkpoint.append(key)
                continue

            if tuple(value.shape) != tuple(current_state[key].shape):
                shape_mismatches[key] = {
                    "checkpoint": tuple(value.shape),
                    "current": tuple(current_state[key].shape),
                }
                continue

            compatible_state[key] = value

        load_result = module.load_state_dict(
            compatible_state,
            strict=False,
        )

        logging.info(
            f"[checkpoint:{label}] loaded "
            f"{len(compatible_state)}/{len(checkpoint_state)} compatible tensors."
        )

        if shape_mismatches:
            logging.warning(
                f"[checkpoint:{label}] skipped "
                f"{len(shape_mismatches)} shape-incompatible tensor(s):"
            )
            for key, shapes in shape_mismatches.items():
                logging.warning(
                    f"  {key}: checkpoint {shapes['checkpoint']} "
                    f"-> current {shapes['current']}"
                )

        if unexpected_in_checkpoint:
            logging.warning(
                f"[checkpoint:{label}] "
                f"{len(unexpected_in_checkpoint)} checkpoint key(s) "
                "do not exist in the current module."
            )

        return {
            "shape_mismatches": shape_mismatches,
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": (
                unexpected_in_checkpoint
                + list(load_result.unexpected_keys)
            ),
        }

    def _load_for_training(
        self,
        ckpt_path: str,
        strict: bool,
    ) -> Tuple[
        nn.Module,
        Optional[nn.Module],
        Optional[torch.optim.Optimizer],
        int,
        int,
    ]:
        """
        Handle training-mode checkpoint loading.

        Set

            setup.allow_shape_mismatch_resume: true

        to continue training from a checkpoint whose architecture differs only
        by resolution-dependent tensor shapes. Compatible tensors are restored;
        incompatible tensors keep their current initialization.

        If the BAM model has any shape mismatch, the old BAM optimizer state is
        intentionally not restored, because Adam moments can retain the old
        tensor shape and fail later at optimizer.step().
        """
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}"
            )

        if self.cfg.setup.distributed:
            map_location = {
                "cuda:%d" % 0:
                "cuda:%d" % self.cfg.setup.local_rank
            }
        else:
            map_location = self.device

        ckpt = torch.load(
            ckpt_path,
            map_location=map_location,
            weights_only=False,
        )

        allow_shape_mismatch_resume = bool(
            self.cfg.setup.get(
                "allow_shape_mismatch_resume",
                False,
            )
        )

        # ----------------------------------------------------------
        # Main model.
        # ----------------------------------------------------------
        model_shape_mismatches = {}

        if "model_state_dict" not in ckpt:
            raise KeyError(
                f"Checkpoint missing 'model_state_dict': {ckpt_path}"
            )

        model_to_load = unwrap_module(self.model)

        if allow_shape_mismatch_resume:
            model_load_info = self._load_compatible_state_dict(
                model_to_load,
                ckpt["model_state_dict"],
                label="model",
            )
            model_shape_mismatches = model_load_info[
                "shape_mismatches"
            ]
        else:
            model_to_load.load_state_dict(
                ckpt["model_state_dict"],
                strict=strict,
            )

        # ----------------------------------------------------------
        # Discriminator.
        # ----------------------------------------------------------
        load_disc = False
        disc_shape_mismatches = {}

        if (
            self.discriminator is not None
            and "disc_state_dict" in ckpt
        ):
            discriminator_to_load = unwrap_module(
                self.discriminator
            )

            if allow_shape_mismatch_resume:
                disc_load_info = self._load_compatible_state_dict(
                    discriminator_to_load,
                    ckpt["disc_state_dict"],
                    label="discriminator",
                )
                disc_shape_mismatches = disc_load_info[
                    "shape_mismatches"
                ]
            else:
                discriminator_to_load.load_state_dict(
                    ckpt["disc_state_dict"],
                    strict=strict,
                )

            load_disc = True
            logging.debug(
                "Discriminator state loaded."
            )

        elif (
            self.discriminator is not None
            and "disc_state_dict" not in ckpt
        ):
            logging.warning(
                "Checkpoint missing discriminator state - "
                "starting fresh discriminator"
            )
        else:
            logging.debug(
                "No discriminator provided, "
                "skipping discriminator state loading."
            )

        # ----------------------------------------------------------
        # Training counters.
        # ----------------------------------------------------------
        # Resume from the epoch/step stored in the checkpoint.
        epoch_resumed = ckpt.get("epoch", 0)
        step_counts = ckpt.get("step_counts", 0)
        best_psnr = ckpt.get("best_psnr", 0.0)
        best_lpips = ckpt.get("best_lpips", 10.0)

        # ----------------------------------------------------------
        # Optimizers.
        # ----------------------------------------------------------
        if self.optimizer1 is not None:
            if model_shape_mismatches:
                logging.warning(
                    "Model parameter shapes changed; NOT loading "
                    "optimizer_model_state_dict. BAM optimizer starts "
                    "with fresh state."
                )
            elif "optimizer_model_state_dict" in ckpt:
                self.optimizer1.load_state_dict(
                    ckpt["optimizer_model_state_dict"]
                )
                logging.debug(
                    "Optimizer state for BAM loaded."
                )
            else:
                logging.warning(
                    "Checkpoint missing optimizer state - "
                    "starting fresh optimizer"
                )

        if self.optimizer2 is not None:
            if disc_shape_mismatches:
                logging.warning(
                    "Discriminator parameter shapes changed; NOT loading "
                    "optimizer_disc_state_dict. Discriminator optimizer "
                    "starts with fresh state."
                )
            elif "optimizer_disc_state_dict" in ckpt:
                self.optimizer2.load_state_dict(
                    ckpt["optimizer_disc_state_dict"]
                )
                logging.debug(
                    "Optimizer state for discriminator loaded."
                )
            else:
                logging.warning(
                    "Checkpoint missing optimizer state - "
                    "starting fresh optimizer"
                )

        # ----------------------------------------------------------
        # Resume log.
        # ----------------------------------------------------------
        resume_kind = (
            "CROSS-RESOLUTION / SHAPE-COMPATIBLE RESUME"
            if allow_shape_mismatch_resume
            else "TRAINING RESUME"
        )

        logging.info(
            f"\n{'='*60}\n"
            f"{resume_kind}\n"
            f"{'='*60}\n"
            f"Main checkpoint: {Path(ckpt_path).name}\n"
            f"Resuming from epoch {epoch_resumed}, "
            f"step {step_counts}\n"
            f"Model shape mismatches skipped: "
            f"{len(model_shape_mismatches)}\n"
            f"Discriminator shape mismatches skipped: "
            f"{len(disc_shape_mismatches)}\n"
            f"{'='*60}"
        )

        # ----------------------------------------------------------
        # Return training objects.
        # ----------------------------------------------------------
        self.model.train()
        self.set_requires_grad()

        if load_disc and self.discriminator is not None:
            self.discriminator.train()
            return (
                self.model,
                self.discriminator,
                self.optimizer1,
                self.optimizer2,
                epoch_resumed,
                step_counts,
                best_psnr,
                best_lpips,
            )

        return (
            self.model,
            None,
            self.optimizer1,
            self.optimizer2,
            epoch_resumed,
            step_counts,
            best_psnr,
            best_lpips,
        )

    def _load_for_inference(self,ckpt_path: str,strict: bool) -> nn.Module:
        """Load checkpoint for inference with separate EMA file."""
        # Determine which checkpoint to use
        if Path(ckpt_path).exists():
            ckpt = torch.load(ckpt_path,map_location=self.device,weights_only=False)
        else:
            raise FileNotFoundError(f"No checkpoint found at: {ckpt_path}\n")
        
        # Load model weights
        if "model_state_dict" in ckpt:
            unwrap_module(self.model).load_state_dict(ckpt["model_state_dict"], strict=strict)
        else:
            raise KeyError(f"Checkpoint missing 'model_state_dict': {ckpt_path}")
        
        # Set to eval mode
        self.model.eval()
        self.set_requires_grad()
        
        # Log inference info
        epoch = ckpt.get("epoch", "unknown")
        logging.info(
            f"\n{'='*60}\n"
            f"INFERENCE SETUP\n"
            f"{'='*60}\n"
            f"Checkpoint: {Path(ckpt_path).name}\n"
            f"Epoch: {epoch}\n"
            f"{'='*60}"
        )
        return self.model    

class GradientChecker:
    def __init__(self):
        pass
    
    def on_grad_check(self, model:nn.Module):
        # Check for None gradients
        if False:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    print(param.grad)
                    print(f"Parameter {name} has gradient.")
    
        # Check for vanishing/exploding gradients
        max_grad_norm = 0.0
        min_grad_norm = float('inf')
        nan_detected = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                if torch.isnan(param.grad).any():
                    nan_detected = True
                    print(f"NaN gradient detected in parameter {name} which has shape: {param.size()}")
                max_grad_norm = max(max_grad_norm, grad_norm)
                min_grad_norm = min(min_grad_norm, grad_norm)
        if max_grad_norm > 2:
            print(f"Max gradient norm: {max_grad_norm:.4e}")
        if min_grad_norm<-2:
            print(f"Min gradient norm: {min_grad_norm:.4e}")
        if nan_detected:
            raise ValueError("Warning: NaN gradients detected!")
