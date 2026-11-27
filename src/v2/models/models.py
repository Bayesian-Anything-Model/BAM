from typing import Union
from collections import defaultdict
from abc import ABC
from omegaconf import DictConfig
import numpy as np

import torch
import torch.nn as nn
from pyiqa import create_metric
from torch.optim import Adam
from torch.nn.parallel import DistributedDataParallel as DDP
import deepinv as dinv
from ram import RAM

from src.v2.utils.distributed_system import is_main_process
from src.v2.physics.stacked_sbm_physics import StackedJointPhysics
from src.v2.physics.forward_models import PhysicsModels, Deblurring
from src.v2.models.discriminator import Discriminator
from src.v2.models.lpips import LPIPS
from src.v2.scheduler.scheduler import SIScheduler
import logging
import math
import os 





class PositionalEmbedding(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels
        half_dim = num_channels // 2
        emb = math.log(10) / (half_dim - 1)
        self.register_buffer('freqs', torch.exp(torch.arange(half_dim) * -emb))
        
    def forward(self, x):
        y = x.to(torch.float32)
        y = y.outer(self.freqs.to(torch.float32))
        y = torch.cat([torch.sin(y), torch.cos(y)], dim=1) * np.sqrt(2)
        return y.to(x.dtype)   

class Models(nn.Module):
    def __init__(
            self, 
            dphys :Deblurring, 
            stacked_dphys :StackedJointPhysics, 
            scheduler :SIScheduler,
            *, 
            device :torch.device, 
            cfg :DictConfig, 
            ram :nn.Module,  
            dtype :torch.dtype = torch.float32
        ):
        r"""
        Docstring for __init__
        
        :param dphys: Description
        :param device: Description
        :param cfg: Description
        :type dtype: torch.dtype
        """
        super().__init__()
        self.dtype = dtype
        self.device = device
        self.cfg = cfg
        self.dphys = dphys
        self.stacked_dphys = stacked_dphys
        self.ram = ram
        self.scheduler = scheduler
        self.sigma_data = self.cfg.diffusion.sigma_data
        self.used_yt=self.cfg.data.used_yt

        # tie embedding dimension with the number of layers in RAM
        self.t_emb_dim = self.cfg.model.t_emb_dim

        # time embedding block
        if self.t_emb_dim is not None:
            self.t_emb_dim = 512

        # self.time_embedding = PositionalEmbedding(self.t_emb_dim)
        # self.logvar_net = nn.Sequential(
        #     nn.Linear(self.t_emb_dim, 1, bias=False),
        #     nn.Sigmoid()
        # )
        
        # set finetuning layers in RAM
        self._set_finetune_layers(verbose=True)
    
    def _set_finetune_layers(self, verbose:bool=False):
        finetune_layers = self.cfg.model.finetune_layers
        if not finetune_layers:
            logging.info("\t ******\t No finetuning layers specified. All layers will be trained.\t ******\t") if verbose else None
            for name, param in self.ram.named_parameters():
                param.requires_grad = True
        else:
            if isinstance(finetune_layers, str):
                finetune_layers = [layer.strip() for layer in finetune_layers.split(",") if layer.strip()]
            else:
                finetune_layers = list(finetune_layers)
            self.cfg.model.finetune_layers = finetune_layers
            for name, param in self.ram.named_parameters():
                if any(name.startswith(prefix) for prefix in finetune_layers):
                    param.requires_grad = True
                    if is_main_process(self.cfg.setup.local_rank):
                        logging.info(f"{name}: requires_grad={param.requires_grad}")
                else:
                    param.requires_grad = False

    def forward(
            self,
            input: torch.Tensor,
            t: Union[torch.Tensor, int, float],
            s: Union[torch.Tensor, int, float] = None,
            logvar_out: bool = False,
            mode: str = "train",
        ) -> torch.Tensor:
        """
        Forward pass for the SI/LSD version.
        """
        if s is None:
            s = t.clone() if torch.is_tensor(t) else t

        self.stacked_dphys.set_noise_model(t=t, s=s, x_shape=input[1].shape)
        y_physics = getattr(self.dphys, "linearized", self.dphys)
        F_theta, features = self.ram(input, physics=self.stacked_dphys, y_physics=y_physics, t=t, s=s)

        if mode == "train":
            logvar = None
            return F_theta, features, logvar

        elif "eval" in mode or "test" in mode or "infer" in mode:
            return F_theta

        else:
            raise ValueError(
                f"Invalid mode: {mode}. Expected 'train', 'eval', 'infer', or 'test'."
            )


    def reset_sigma_y(self, t):
        """
        Kept only for backward compatibility.

        In the SI/LSD version, there is no TrigFlow-dependent sigma state to reset.
        The conditioning corruption is handled explicitly in scheduler.sample_yt(...),
        and input normalization is handled in StackedJointPhysics.forward(...).
        """
        self.sigma_t = None
        self.sigma_t_y = None
        self.sigma_op = None
        return None
    
