import logging

import torch 
import torch.nn as nn 
from omegaconf import DictConfig
from abc import ABC, abstractmethod
import deepinv as dinv

from src.v2.utils.motionblur import Kernel
import numpy as np

class BaseKernel(ABC):
    def __init__(self, cfg:DictConfig, device:torch.device=torch.device("cpu")):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.sigma_kernel_min = cfg.problems.sigma_kernel_min
        self.sigma_kernel_max = cfg.problems.sigma_kernel_max
        self.dtype = torch.float32

    def __call__(self):
        raise NotImplementedError
    
    def gaussian_kernel_simple(self, kernel_size=5, std = 10.0):
        c = int((kernel_size - 1)/2)
        v = torch.arange(-kernel_size + c+1, kernel_size - c, dtype = self.dtype).reshape(-1,1)
        func = lambda x: torch.exp(-0.5*(x**2)/(std))
        val = torch.stack([func(a) for a in v])
        kernel = torch.zeros(kernel_size, kernel_size)
        kernel[c,:] = val.reshape(-1)
        kernel /= torch.sum(kernel.ravel())
        return kernel.unsqueeze(0).unsqueeze(0).to(self.device)
    
__KERNELS__ = {}

def register_kernel(name):
    def wrapper(cls):
        if name in __KERNELS__:
            raise ValueError(f"Kernel {name} is already registered.")
        __KERNELS__[name] = cls
        return cls
    return wrapper

def get_kernel(name:str, cfg:DictConfig, device:torch.device=torch.device("cpu")) -> BaseKernel:
    if name not in __KERNELS__:
        raise ValueError(f"Kernel {name} is not registered.")
    return __KERNELS__[name](cfg, device)

    
@register_kernel(name ="gaussian")
class GaussianKernel(BaseKernel):
    def __init__(self, cfg:DictConfig, device:torch.device=torch.device("cpu")):
        super().__init__(cfg, device)
        self.sigma_kernel = cfg.problems.sigma_kernel
        self.random_sigma = cfg.problems.random_sigma
        self.device = device

    def __call__(self):
        sigma_kernel = self.sigma_kernel
        if sigma_kernel<=1 and self.cfg.data.name=="imagenet": # for imagenet, we use simple gaussian kernel when sigma is small to avoid large kernel size
            kernel = self._gaussian_blur_simple(kernel_size=5, std=sigma_kernel)
        else:
            kernel = self._gaussian_blur(sigma_kernel)
        return kernel

    def _gaussian_blur(self, sigma_kernel:float):
        filter = dinv.physics.blur.gaussian_blur(sigma=sigma_kernel)
        return filter
    def _gaussian_blur_simple(self, kernel_size=5, std = 10.0):
        c = int((kernel_size - 1)/2)
        v = torch.arange(-kernel_size + c+1, kernel_size - c, dtype = self.dtype).reshape(-1,1)
        func = lambda x: torch.exp(-0.5*(x**2)/(std))
        val = torch.stack([func(a) for a in v])
        kernel = torch.zeros(kernel_size, kernel_size)
        kernel[c,:] = val.reshape(-1)
        kernel /= torch.sum(kernel.ravel())
        return kernel.unsqueeze(0).unsqueeze(0).to(self.device)

@register_kernel(name ="motion")
class MotionKernel(BaseKernel):
    def __init__(self, cfg:DictConfig, device:torch.device=torch.device("cpu")):
        super().__init__(cfg, device)
        self.kernel_size = cfg.problems.kernel_size

    def __call__(self):
        kernel = self._motion_blur()
        return kernel

    def _motion_blur(self):
        kernel = Kernel(size=(self.kernel_size, self.kernel_size), intensity=0.5)
        filter = torch.tensor(kernel.kernelMatrix, dtype=torch.float32)
        filter = filter.unsqueeze(0).unsqueeze(0).to(self.device)
        return filter
    
@register_kernel(name ="uniform")
class UniformKernel(BaseKernel):
    def __init__(self, cfg:DictConfig, device:torch.device=torch.device("cpu")):
        super().__init__(cfg, device)
        self.kernel_size = cfg.problems.kernel_size
    def __call__(self):
        kernel = self._uniform_blur()
        return kernel

    def _uniform_blur(self):
        filter = torch.ones((1, 1, self.kernel_size, self.kernel_size), device=self.device) / (self.kernel_size * self.kernel_size)
        return filter

@register_kernel(name ="general")
class GeneralKernel(BaseKernel):
    def __init__(self, cfg:DictConfig, device:torch.device=torch.device("cpu")):
        super().__init__(cfg, device)
        self.kernel_list = cfg.problems.kernel_list
        self.sigma_kernel = cfg.problems.sigma_kernel
        self.kernel_size = cfg.problems.kernel_size
        self.random_sigma = cfg.problems.random_sigma
        self.ii=0

    def __call__(self):
        if self.cfg.status == "train" or self.cfg.status == "debug":
            k_index =np.random.choice(np.arange(len(self.kernel_list)),  p=np.ones(len(self.kernel_list))/len(self.kernel_list))  
            kernel_name = self.kernel_list[k_index.item()]
        else:
            kernel_name = self.cfg.problems.kernel_name_eval  

        logging.info(f"Randomly selected kernel: {kernel_name}")

        if kernel_name == "gaussian":
            kernel = self._gaussian_blur()
        elif kernel_name == "motion":
            kernel = self._motion_blur()
        elif kernel_name == "uniform":
            kernel = self._uniform_blur()
        else:
            raise ValueError(f"Unsupported kernel type: {kernel_name}. Supported types during inference are: gaussian, motion, uniform.")
        return kernel

    def _gaussian_blur(self):
        if self.random_sigma and self.cfg.status == "train" or self.cfg.status == "debug":
            ksizes = np.arange(2, 5.1, step=0.5)
            self.sigma_kernel = np.random.choice(ksizes, p=np.ones(len(ksizes))/len(ksizes))

        print(f"Using kernel: {self.sigma_kernel} for gaussian blur")  # Debug print to check the selected sigma value
        filter = dinv.physics.blur.gaussian_blur(sigma=self.sigma_kernel)
        return filter

    def _motion_blur(self):
        kernel = Kernel(size=(self.kernel_size, self.kernel_size), intensity=0.5)
        filter = torch.tensor(kernel.kernelMatrix, dtype=torch.float32)
        filter = filter.unsqueeze(0).unsqueeze(0).to(self.device)
        return filter
    
    def _uniform_blur(self):
        filter = torch.ones((1, 1, self.kernel_size, self.kernel_size), device=self.device) / (self.kernel_size * self.kernel_size)
        return filter