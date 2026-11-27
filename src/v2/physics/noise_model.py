# inverse_problems.py
from abc import ABC, abstractmethod
import sys
sys.path.append('./')

import torch
from omegaconf import OmegaConf

# noise models base class
class NoiseModel(ABC):
    def __init__(self, cfg: OmegaConf, device='cpu'):
        r"""
        Docstring for __init__
        
        :param self: Description
        :param cfg: Description
        :type cfg: OmegaConf
        :param device: Description
        """
        self.cfg = cfg  
        # self.sigma = torch.tensor([self.cfg.noise.sigma_y], device=device)
        self.sigma = self.cfg.noise.sigma_y
        self.device = device

    # add noise to data
    def add_noise(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Docstring for add_noise
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :return: Description
        :rtype: Tensor
        """
        raise NotImplementedError
    
    # log likelihood
    def logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic) -> torch.Tensor:
        r"""
        Docstring for add_noise
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :return: Description
        :rtype: Tensor
        """
        raise NotImplementedError
    
    # gradient of log likelihood
    def grad_logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic) -> torch.Tensor:
        r"""
        Docstring for add_noise
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :return: Description
        :rtype: Tensor
        """
        raise NotImplementedError
    
__NOISE_MODELS_REGISTRY__ = {}

# register noise model
def register_noise_model(name: str):
    def register_noise_model_cls(cls):
        if name in __NOISE_MODELS_REGISTRY__:
            raise ValueError(f"Cannot register duplicate noise model ({name})")
        __NOISE_MODELS_REGISTRY__[name] = cls
        return cls
    return register_noise_model_cls 

# get noise model from registry
def get_noise_model(name: str, cfg: OmegaConf, device='cpu')-> NoiseModel:
    if name not in __NOISE_MODELS_REGISTRY__:
        raise ValueError(f"Noise model {name} not found in registry")
    noise_model_cls = __NOISE_MODELS_REGISTRY__[name]
    return noise_model_cls(cfg, device=device)

    
@register_noise_model(name="gaussian")
class GaussianNoiseModel(NoiseModel):
    def __init__(self, cfg: OmegaConf, device='cpu'):
        r"""
        Docstring for __init__
        
        :param self: Description
        :param cfg: Description
        :type cfg: OmegaConf
        :param device: Description
        """
        self.device = device
        self.cfg = cfg
        self.sigma = self.cfg.noise.sigma_y

    def add_noise(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        r"""
        Docstring for add_noise
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        if "mask" in kwargs:
            mask = kwargs.get("mask", None)
            if not torch.is_tensor(mask):
                mask= torch.from_numpy(mask).to(x.device)
        else:
            mask = torch.ones(1).to(x.device)

        mask = mask * torch.ones_like(x)
        noise = torch.randn_like(x) * self.sigma
        return mask * x + noise
    
    def logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic, **kwargs) -> torch.Tensor:
        r"""
        Docstring for logpyx
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param x_noisy: Description
        :type x_noisy: torch.Tensor
        :param physic: Description
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        x_blur = physic.A(x, **kwargs)
        residual = x_noisy - x_blur
        logl = torch.linalg.matrix_norm(residual, ord='fro')**2 / (2 * self.sigma**2)
        return -logl
    
    def grad_logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic, **kwargs) -> torch.Tensor:
        r"""
        Docstring for logpyx
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param x_noisy: Description
        :type x_noisy: torch.Tensor
        :param physic: Description
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        x_blur = physic.A(x, **kwargs)
        residual = x_noisy - x_blur
        return -physic.AT(residual, **kwargs) / (self.sigma**2)
    
    def __call__(self, x, **kwargs):
        return self.add_noise(x, **kwargs)
    
@register_noise_model(name="poisson")
class PoissonNoiseModel():
    def __init__(self, cfg: OmegaConf, device='cpu'):
        r"""
        Docstring for __init__
        
        :param self: Description
        :param cfg: Description
        :type cfg: OmegaConf
        :param device: Description
        """
        self.scale = cfg.noise.poisson_scale
        self.device = device

    def add_noise(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        r"""
        Docstring for add_noise
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        noisy = torch.poisson(x * self.scale) / self.scale
        return noisy
    
    def logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic, **kwargs) -> torch.Tensor:
        r"""
        Docstring for logpyx
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param x_noisy: Description
        :type x_noisy: torch.Tensor
        :param physic: Description
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        x_blur = physic.A(x)
        logl = torch.sum(x_noisy * torch.log(x_blur + 1e-10) - x_blur)
        return logl
    
    def grad_logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor, physic, **kwargs) -> torch.Tensor:
        r"""
        Docstring for logpyx
        
        :param self: Description
        :param x: Description
        :type x: torch.Tensor
        :param x_noisy: Description
        :type x_noisy: torch.Tensor
        :param physic: Description
        :param kwargs: Description
        :return: Description
        :rtype: Tensor
        """
        x_blur = physic.A(x)
        residual = (x_noisy / (x_blur + 1e-10)) - 1
        return physic.AT(residual)

