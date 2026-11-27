# forward_models.py
from typing import Union
import numpy as np
import sys
sys.path.append('./')

from abc import ABC, abstractmethod
import deepinv as dinv
import torch
from omegaconf import DictConfig, OmegaConf
from src.v2.utils.motionblur import Kernel
from src.v2.physics.noise_model import get_noise_model
from src.v2.physics.kernels import get_kernel
import logging
from src.v2.physics.blur_sampling import BatchBlurFFT

# forward models base class
class PhysicsModels(ABC):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.H = cfg.data.im_size
        self.W = cfg.data.im_size
        self.forward_model = None
        # noise model
        self.noise_model = get_noise_model(cfg.noise.type, cfg, device = self.device)
    
    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A(x, **kwargs)
    
    def AT(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(x, **kwargs)
    
    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(x, **kwargs)
    
    def __call__(self, x, **kwargs):
        return self.noise_model(self.A(x, **kwargs), **kwargs)  


__OPERATORS_REGISTRY__ = {}

# register physics model
def register_physics_model(name: str):
    def register_physics_model_cls(cls):
        if name in __OPERATORS_REGISTRY__:
            raise ValueError(f"Cannot register duplicate physics model ({name})")
        __OPERATORS_REGISTRY__[name] = cls
        return cls
    return register_physics_model_cls

# get physics model from registry
def get_physics_model(name:str, cfg:DictConfig, device:torch.device) -> PhysicsModels:
    if name.lower() not in __OPERATORS_REGISTRY__:
        raise ValueError(f"Physics model {name} not found in registry")
    physics_model_cls = __OPERATORS_REGISTRY__[name.lower()]
    return physics_model_cls(cfg, device)


@register_physics_model(name="ct")
@register_physics_model(name="tomography")
class Tomography(PhysicsModels):
    """Sparse parallel-beam CT in the paper's normalized image coordinates."""

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        from src.v2.physics.tomography import DifferentiableTomography

        count = cfg.problems.get("angles", 51)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("problems.angles must be a positive integer.")
        # Explicit degrees avoid differences in DeepInv's integer-angle API.
        angles = torch.arange(count, device=device, dtype=torch.float32) * (180.0 / count)
        self.forward_model = DifferentiableTomography(
            angles=angles,
            img_width=int(cfg.data.im_size),
            circle=False,
            normalize=bool(cfg.problems.get("normalize", True)),
            adjoint_via_backprop=True,
            parallel_computation=bool(cfg.problems.get("parallel_computation", False)),
            device=device,
        )

    def set_noise_model(self, sigma=None, **kwargs):
        if sigma is not None:
            self.noise_model.sigma = torch.as_tensor(sigma, device=self.device)

    def logpyx(self, x, x_noisy):
        return self.noise_model.logpyx(x, x_noisy, self)

    def grad_logpyx(self, x, x_noisy):
        # Gaussian score is +A*(y-Ax)/sigma^2 in image coordinates.
        if self.cfg.noise.type == "gaussian":
            return self.A_adjoint(x_noisy - self.A(x)) / self.noise_model.sigma**2
        return self.noise_model.grad_logpyx(x, x_noisy, self)

    def A_dagger(self, y, **kwargs):
        return self.forward_model.A_dagger(y, **kwargs)


@register_physics_model(name="deblurring")
class Deblurring(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        self.device = device
        self.cfg = cfg
        chls = self.cfg.data.im_channels
        im_size = self.cfg.data.im_size
        self.ii = 0
        # Only new evaluation observations resample. BAM's training-time A(x)
        # and __call__(x) continue to share the trainer's chosen operator.
        self.resample_kernel = bool(cfg.problems.get("resample_kernel", True))

        self.ksize = cfg.problems.sigma_kernel
        self.noise_model = get_noise_model(cfg.noise.type, cfg, device=self.device)
        self.Kernel = self._get_kernel_generator()

        # Set noise model.
        self.set_noise_model(sigma=self.cfg.noise.sigma_y)

        # Set physics.
        if self._is_random_train_operator():
            logging.info("Using random kernel with random sigma for deblurring.")
            self.wrapper = lambda filter: dinv.physics.BlurFFT(
                img_size=(chls, im_size, im_size),
                filter=filter,
                device=self.device,
                noise_model=self.noise_model,
            ).to(self.device)

            # Important: in the trainer, A(batch) may be called before __call__(batch).
            # Therefore forward_model must already exist after construction.
            self.reset_random_operator()
        else:
            self.filter = self.Kernel().to(self.device)
            self.forward_model = BatchBlurFFT(
                img_size=(chls, im_size, im_size),
                filter=self.filter,
                device=self.device,
                noise_model=self.noise_model,
            ).to(self.device)

    def _get_kernel_generator(self):
        return get_kernel(name=self.cfg.problems.kernel_name, cfg=self.cfg, device=self.device)

    def _is_random_train_operator(self) -> bool:
        return (
            self.cfg.problems.kernel_name == "general"
            and (self.cfg.status == "train" or self.cfg.status == "debug")
        )

    def reset_random_operator(self):
        """
        Sample a new random blur operator and store it in self.forward_model.

        In general-problem training, the trainer usually rebuilds/switches the
        physics object per batch. This method makes sure that all calls within
        the same batch, such as A(batch), A_adjoint(...), and __call__(batch),
        use the same sampled kernel.
        """
        self.filter = self.Kernel().to(self.device)
        self.forward_model = self.wrapper(self.filter)

    def _ensure_forward_model(self):
        if self.forward_model is None:
            if self._is_random_train_operator():
                self.reset_random_operator()
            else:
                raise RuntimeError("Deblurring.forward_model is None outside random train/debug mode.")

    # Get convolution kernel.
    def _get_kernel(self):
        logging.info(f"Setting up the kernel for deblurring with kernel type: {self.cfg.problems.kernel_name}\n\n\n")

        if self.cfg.problems.kernel_name == 'gaussian':
            filter = dinv.physics.blur.gaussian_blur(sigma=self.ksize)
        elif self.cfg.problems.kernel_name == 'motion':
            kernel = Kernel(size=(61, 61), intensity=0.5)
            filter = torch.tensor(kernel.kernelMatrix, dtype=torch.float32)
            filter = filter.unsqueeze(0).unsqueeze(0).to(self.device)
        elif self.cfg.problems.kernel_name == 'uniform':
            filter = torch.ones((1, 1, self.ksize, self.ksize), device=self.device) / (self.ksize * self.ksize)
        elif self.cfg.problems.kernel_name == "general":
            if "eval" in self.cfg.status or "test" in self.cfg.status or "info" in self.cfg.status:
                k_name = self.cfg.problems.kernel_name
                ksize = self.ksize
                random_sigma = False
            else:
                kernels_names = ["gaussian", "motion"]
                k_index = np.random.choice(np.arange(len(kernels_names)), p=np.ones(len(kernels_names)) / len(kernels_names))
                k_name = kernels_names[k_index]
                logging.info(f"Randomly selected kernel: {k_name}")
                random_sigma = self.cfg.problems.random_sigma
            if k_name == 'gaussian':
                if random_sigma:
                    ksizes = np.arange(self.cfg.problems.sigma_kernel_min, self.cfg.problems.sigma_kernel_max + 0.1, step=0.5)
                    ksize = np.random.choice(ksizes, p=np.ones(len(ksizes)) / len(ksizes))
                    logging.info(f"Randomly selected kernel size for gaussian blur: {ksize}")
                else:
                    ksize = self.ksize
                filter = dinv.physics.blur.gaussian_blur(sigma=ksize)
            elif k_name == 'motion':
                kernel_size = self.cfg.problems.kernel_size
                kernel = Kernel(size=(kernel_size, kernel_size), intensity=0.5)
                motion_filter = torch.tensor(kernel.kernelMatrix, dtype=torch.float32)
                filter = motion_filter.unsqueeze(0).unsqueeze(0).to(self.device)
            elif k_name == 'uniform':
                ksizes = np.arange(9, 31, step=2)
                ksize = np.random.choice(ksizes, p=np.ones(len(ksizes)) / len(ksizes))
                logging.info(f"Randomly selected kernel size for uniform blur: {ksize}")
                filter = torch.ones((1, 1, ksize, ksize), device=self.device) / (ksize * ksize)
            else:
                raise ValueError(f"Unexpected kernel type sampled from general: {k_name}")
        else:
            raise ValueError(f"Unexpected kernel type {self.cfg.problems.kernel_name}")
        filter = filter.to(self.device)
        return filter

    def set_noise_model(self, sigma: Union[torch.Tensor, float] = None, **kwargs):
        if sigma is not None:
            sigma = sigma.to(self.device) if torch.is_tensor(sigma) else torch.tensor(sigma).to(self.device)
            self.noise_model.sigma = sigma

    def logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor) -> torch.Tensor:
        self._ensure_forward_model()
        return self.noise_model.logpyx(x, x_noisy, self)

    def grad_logpyx(self, x: torch.Tensor, x_noisy: torch.Tensor) -> torch.Tensor:
        self._ensure_forward_model()
        return self.noise_model.grad_logpyx(x, x_noisy, self)

    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self._ensure_forward_model()
        return self.forward_model.A_adjoint(x, **kwargs)

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self._ensure_forward_model()
        return self.forward_model.A(x, **kwargs)

    def __call__(self, x, **kwargs):
        if self.cfg.status not in ("train", "debug"):
            return self.simulate_observation(x, **kwargs)
        # Keep BAM training's A(batch) and dphys(batch) on the same kernel.
        self._ensure_forward_model()
        if hasattr(self, "noise_model"):
            return self.noise_model(self.forward_model.A(x, **kwargs), **kwargs)
        else:
            raise ValueError("The noise model is not defined to simulate the noisy observation y.")

    def simulate_observation(self, x, **kwargs):
        """Draw one kernel per image for a new synthetic observation only."""
        self._ensure_forward_model()
        if self.resample_kernel:
            self.filter = torch.cat([self.Kernel().to(self.device) for _ in range(x.shape[0])])
        # Update in place: RAM holds a reference to this same physics object.
        self.forward_model.img_size = tuple(x.shape[1:])
        self.forward_model.update_parameters(filter=self.filter)
        return self.noise_model(self.forward_model.A(x), **kwargs)

@register_physics_model(name="deblurring_gaussian_lsun")
class FixedGaussianDeblurring(Deblurring):
    """Finite 2D Gaussian blur with circular boundaries.

    LSUN uses a 9x9 kernel with (sigma_x, sigma_y)=(20, 1), as in
    arXiv:2507.02686v1, Appendix B.3. These are standard deviations.
    """

    def _get_kernel_generator(self):
        return self._get_kernel

    def _is_random_train_operator(self) -> bool:
        return False

    def _kernel_coordinates(self):
        kernel_size = self.cfg.problems.kernel_size
        if (
            isinstance(kernel_size, bool)
            or not isinstance(kernel_size, int)
            or kernel_size <= 0
            or kernel_size % 2 == 0
        ):
            raise ValueError("problems.kernel_size must be a positive odd integer.")
        if kernel_size > min(self.H, self.W):
            raise ValueError("problems.kernel_size must not exceed the image size.")

        coords = torch.arange(kernel_size, dtype=torch.float32, device=self.device)
        return coords - kernel_size // 2

    def _get_kernel(self):
        coords = self._kernel_coordinates()
        sigma = self.ksize
        if isinstance(sigma, (int, float)):
            sigma = (sigma, sigma)
        sigma = torch.tensor(list(sigma), dtype=torch.float32, device=self.device)
        if sigma.shape != (2,) or not torch.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError(
                "problems.sigma_kernel must be a positive finite scalar or "
                "a pair of positive finite values [sigma_x, sigma_y]."
            )

        horizontal = torch.exp(-0.5 * (coords / sigma[0]).square())
        vertical = torch.exp(-0.5 * (coords / sigma[1]).square())
        kernel = torch.outer(vertical, horizontal)
        return (kernel / kernel.sum()).unsqueeze(0).unsqueeze(0)


@register_physics_model(name="deblurring_gaussian_imagenet")
class ImageNetGaussianDeblurring(FixedGaussianDeblurring):
    """Match the supplied gaussian_kernel function on the central row only.

    sigma_kernel is the function's ``std`` argument: it appears directly
    in exp(-0.5*x**2/std), so it acts as a variance. Both presets use 10.0.
    """

    def _get_kernel(self):
        coords = self._kernel_coordinates()
        std = self.ksize
        if (
            isinstance(std, bool)
            or not isinstance(std, (int, float))
            or not np.isfinite(std)
            or std <= 0
        ):
            raise ValueError("problems.sigma_kernel must be a positive finite scalar.")
        size = coords.numel()
        kernel = torch.zeros((size, size), dtype=torch.float32, device=self.device)
        kernel[size // 2, :] = torch.exp(-0.5 * coords.square() / std)
        return (kernel / kernel.sum()).unsqueeze(0).unsqueeze(0)


@register_physics_model(name="super_resolution_bicubic")
class SuperResolution(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        self.device = device
        self.cfg = cfg

        # Backward-compatible fixed factor.
        fixed_factor = int(cfg.problems.get("downscaling_factor", 4))

        # Optional inner SR distribution, used only after the outer trainer
        # has selected super_resolution_bicubic.
        configured_factors = cfg.problems.get("downscaling_factors", None)
        configured_probs = cfg.problems.get("downscaling_probs", None)

        if configured_factors is None:
            factors = [fixed_factor]
        else:
            factors = [int(value) for value in list(configured_factors)]

        if len(factors) == 0:
            raise ValueError(
                "problems.downscaling_factors must contain at least one factor."
            )
        if any(factor <= 1 for factor in factors):
            raise ValueError(
                f"All SR factors must be greater than 1, got {factors}."
            )

        if configured_probs is None:
            probs = np.ones(len(factors), dtype=np.float64)
        else:
            probs = np.asarray(
                [float(value) for value in list(configured_probs)],
                dtype=np.float64,
            )

        if probs.shape[0] != len(factors):
            raise ValueError(
                "problems.downscaling_probs and "
                "problems.downscaling_factors must have the same length."
            )
        if np.any(probs < 0.0) or float(probs.sum()) <= 0.0:
            raise ValueError(
                f"Invalid SR probabilities: {probs.tolist()}."
            )
        probs = probs / probs.sum()

        random_sr = bool(cfg.problems.get("random", False))
        training_mode = str(cfg.status).lower() in {
            "train",
            "debug",
            "debugging",
        }

        if random_sr and training_mode and len(factors) > 1:
            self.downscaling_factor = int(
                np.random.choice(factors, p=probs)
            )
        else:
            self.downscaling_factor = int(
                cfg.problems.get(
                    "downscaling_factor_eval",
                    fixed_factor,
                )
            )

        self.downscaling_factors = factors
        self.downscaling_probs = probs

        # noise model
        self.noise_model = get_noise_model(
            name=cfg.problems.noise_type,
            cfg=self.cfg,
            device=self.device,
        )

        # set physics model
        chls = self.cfg.data.im_channels
        im_size = self.cfg.data.im_size

        if im_size % self.downscaling_factor != 0:
            raise ValueError(
                f"Image size {im_size} is not divisible by the selected "
                f"SR factor {self.downscaling_factor}."
            )

        self.forward_model = dinv.physics.Downsampling(
            img_size=(chls, im_size, im_size),
            factor=self.downscaling_factor,
            device=self.device,
            noise_model=self.noise_model,
            filter="bicubic",
            padding="reflect",
        ).to(self.device)

        logging.info(
            "Using bicubic SR factor x%s (candidates=%s, probs=%s).",
            self.downscaling_factor,
            self.downscaling_factors,
            self.downscaling_probs.tolist(),
        )

    def set_noise_model(
        self,
        sigma: Union[torch.Tensor, float] = None,
        **kwargs,
    ):
        """
        Docstring for set_noise_model
        :param sigma (Union[torch.Tensor, float]): Description
        :param kwargs: Description
        """
        if sigma is not None:
            sigma = (
                sigma.to(self.device)
                if torch.is_tensor(sigma)
                else torch.tensor(sigma).to(self.device)
            )
            self.noise_model.sigma = sigma

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A(x)

    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(x)

    def logpyx(
        self,
        x: torch.Tensor,
        x_noisy: torch.Tensor,
    ) -> torch.Tensor:
        return self.noise_model.logpyx(x, x_noisy, self)

    def grad_logpyx(
        self,
        x: torch.Tensor,
        x_noisy: torch.Tensor,
    ) -> torch.Tensor:
        return self.noise_model.grad_logpyx(x, x_noisy, self)

    def __call__(self, x, **kwargs):
        if hasattr(self, "noise_model"):
            return self.noise_model(
                self.A(x, **kwargs),
                **kwargs,
            )
        else:
            raise ValueError(
                "The noise model is not defined to simulate "
                "the noisy observation y."
            )


@register_physics_model(name="inpainting")
class Inpainting(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        self.cfg = cfg
        self.device = device
        chls = self.cfg.data.im_channels
        im_size = self.cfg.data.im_size

        # Set physics.
        if self._is_random_train_operator():
            logging.info("Using random inpainting mask for training/debug.")
            self.wrapper = lambda mask: dinv.physics.Inpainting(
                tensor_size=(chls, im_size, im_size),
                mask=mask,
                noise_model=self.noise_model,
            ).to(self.device)

            # Important: A(batch) can be called before __call__(batch).
            self.reset_random_operator()
        else:
            self.mask = self._get_mask()
            self.forward_model = dinv.physics.Inpainting(
                tensor_size=(chls, im_size, im_size),
                mask=self.mask,
                noise_model=self.noise_model,
            ).to(self.device)

    def _is_random_train_operator(self) -> bool:
        return (
            bool(self.cfg.problems.random)
            and (self.cfg.status == "train" or self.cfg.status == "debug")
        )

    def reset_random_operator(self):
        """
        Sample a new random mask and store the corresponding forward model.

        This guarantees that A(batch), A_adjoint(...), and __call__(batch) use
        the same mask within the same training iteration.
        """
        self.mask = self._get_mask()
        self.forward_model = self.wrapper(self.mask)

    def _ensure_forward_model(self):
        if self.forward_model is None:
            if self._is_random_train_operator():
                self.reset_random_operator()
            else:
                raise RuntimeError("Inpainting.forward_model is None outside random train/debug mode.")

    def set_noise_model(self, sigma: Union[torch.Tensor, float] = None, **kwargs):
        if sigma is not None:
            sigma = sigma.to(self.device) if torch.is_tensor(sigma) else torch.tensor(sigma).to(self.device)
            self.noise_model.sigma = sigma

    def _get_mask(self) -> torch.Tensor:
        mask = torch.ones((1, self.H, self.W), device=self.device)
        # Define mask region.
        if "box_mask" in self.cfg.problems.type:
            size = int(self.cfg.problems.mask_prop * self.H)
            if "center_squared" in self.cfg.problems.mask_position:
                mask[:, self.H // 2 - size // 2:self.H // 2 + size // 2,
                     self.W // 2 - size // 2:self.W // 2 + size // 2] = 0
            elif "center_rectangle" in self.cfg.problems.mask_position:
                height = size // 5 * 2
                width = size // 5 * 8
                mask[:, self.H // 2 - height // 2 - 35:self.H // 2 + height // 2 - 35,
                     self.W // 2 - width // 2 - 2:self.W // 2 + width // 2 + 2] = 0
            elif "random_squared" in self.cfg.problems.mask_position:
                top = torch.randint(0, self.H - size, (1,)).item()
                left = torch.randint(0, self.W - size, (1,)).item()
                mask[:, top:top + size, left:left + size] = 0
            elif "random_rectangle" in self.cfg.problems.mask_position:
                height = size // 5 * 2
                width = size // 5 * 8
                top = torch.randint(0, self.H - height, (1,)).item()
                left = torch.randint(0, self.W - width, (1,)).item()
                mask[:, top:top + height, left:left + width] = 0
            else:
                raise ValueError(f"Unexpected mask position {self.cfg.problems.mask_position}")
        elif "random_mask" in self.cfg.problems.type:
            mask_rate = self.cfg.problems.mask_rate
            aux = torch.rand_like(mask)
            mask[aux < mask_rate] = 0
        else:
            raise ValueError(f"Unexpected mask type {self.cfg.problems.type}")
        return mask

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self._ensure_forward_model()
        return self.forward_model.A(x, **kwargs)

    def AT(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self._ensure_forward_model()
        return self.forward_model.A_adjoint(x, **kwargs)

    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self._ensure_forward_model()
        return self.forward_model.A_adjoint(x, **kwargs)

    def __call__(self, x, **kwargs):
        # Do not resample here. Otherwise A(batch) and dphys(batch) can silently
        # use different masks inside the same training iteration.
        self._ensure_forward_model()
        if hasattr(self, "noise_model"):
            return self.forward_model.A(self.noise_model(x, **kwargs), **kwargs)
        else:
            raise ValueError("The noise model is not defined to simulate the noisy observation y.")

class _FlattenedStructuredRandomCS(dinv.physics.LinearPhysics):
    """
    Memory-efficient DeepInv structured-random compressed sensing.

    The adapter flattens a BCHW image to (1, 1, n), applies a DeepInv
    StructuredRandom operator with output shape (1, 1, m), and reshapes the
    adjoint result back to BCHW.
    """

    def __init__(
        self,
        img_size,
        m: int,
        device: torch.device,
        rng: torch.Generator,
        n_layers: float = 1.0,
    ):
        super().__init__(
            device=device,
            solver="CG",
            implicit_backward_solver=False,
        )

        self.image_size = tuple(int(value) for value in img_size)
        self.n = int(np.prod(self.image_size))
        self.m = int(m)

        self.structured_operator = dinv.physics.StructuredRandom(
            img_size=(1, 1, self.n),
            output_size=(1, 1, self.m),
            n_layers=float(n_layers),
            device=device,
            rng=rng,
        ).to(device)

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        batch_size = x.shape[0]
        x_flat = x.reshape(batch_size, 1, 1, self.n)

        y = self.structured_operator.A(
            x_flat,
            **kwargs,
        )

        # Preserve a BCHW-like shape so that the stacked-physics scaling
        # [B,1,1,1] broadcasts only across measurement coordinates.
        return y.reshape(batch_size, 1, 1, self.m)

    def A_adjoint(
        self,
        y: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        batch_size = y.shape[0]
        y_flat = y.reshape(batch_size, 1, 1, self.m)
        x = self.structured_operator.A_adjoint(
            y_flat,
            **kwargs,
        )
        return x.reshape(
            batch_size,
            *self.image_size,
        )


@register_physics_model(name="compressed_sensing")
class CompressedSensing(PhysicsModels):
    """
    Compressed sensing using DeepInv operators.

    Config fields under cfg.problems:
        m: exact measurement count. If null/absent, use
           round(m_ratio * C * H * W).
        m_ratio: default 0.25.
        backend: "structured" (default) or "dense".
        random: draw a new operator seed whenever the outer trainer selects CS.
        rng_seed: fixed seed when random is false.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        device: torch.device,
    ):
        super().__init__(cfg, device)

        self.cfg = cfg
        self.device = device
        self.img_size = (
            int(cfg.data.im_channels),
            int(cfg.data.im_size),
            int(cfg.data.im_size),
        )
        self.n = int(np.prod(self.img_size))

        configured_m = cfg.problems.get("m", None)
        self.m_ratio = float(
            cfg.problems.get("m_ratio", 0.25)
        )

        if configured_m is None:
            self.m = int(round(self.m_ratio * self.n))
        else:
            self.m = int(configured_m)
            self.m_ratio = self.m / float(self.n)

        if not 1 <= self.m <= self.n:
            raise ValueError(
                f"Compressed-sensing m must satisfy 1 <= m <= {self.n}, "
                f"got {self.m}."
            )

        self.noise_model = get_noise_model(
            name=cfg.problems.get(
                "noise_type",
                cfg.noise.type,
            ),
            cfg=self.cfg,
            device=self.device,
        )

        training_mode = str(cfg.status).lower() in {
            "train",
            "debug",
            "debugging",
        }
        random_operator = bool(
            cfg.problems.get("random", False)
        )

        if random_operator and training_mode:
            seed = int(
                np.random.randint(0, 2**31 - 1)
            )
        else:
            default_seed = int(
                cfg.setup.get("seed", 0)
            )
            seed = int(
                cfg.problems.get(
                    "rng_seed",
                    default_seed,
                )
            )

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        self.operator_seed = seed

        self.backend = str(
            cfg.problems.get(
                "backend",
                "structured",
            )
        ).lower()

        if self.backend in {"structured", "structured_random"}:
            self.forward_model = _FlattenedStructuredRandomCS(
                img_size=self.img_size,
                m=self.m,
                device=self.device,
                rng=generator,
                n_layers=float(
                    cfg.problems.get(
                        "n_layers",
                        1.0,
                    )
                ),
            ).to(self.device)

        elif self.backend in {"dense", "gaussian"}:
            channelwise = bool(
                cfg.problems.get(
                    "channelwise",
                    False,
                )
            )

            dense_n = (
                int(np.prod(self.img_size[1:]))
                if channelwise
                else self.n
            )
            matrix_entries = int(self.m * dense_n)
            max_entries = int(
                cfg.problems.get(
                    "dense_max_entries",
                    100_000_000,
                )
            )
            allow_large_dense = bool(
                cfg.problems.get(
                    "allow_large_dense",
                    False,
                )
            )

            if (
                matrix_entries > max_entries
                and not allow_large_dense
            ):
                raise ValueError(
                    "The requested dense compressed-sensing matrix has "
                    f"{matrix_entries:,} entries. Use backend='structured', "
                    "reduce m, or explicitly set allow_large_dense=true."
                )

            self.forward_model = dinv.physics.CompressedSensing(
                m=self.m,
                img_size=self.img_size,
                channelwise=channelwise,
                device=self.device,
                rng=generator,
            ).to(self.device)

        else:
            raise ValueError(
                f"Unknown compressed-sensing backend {self.backend!r}. "
                "Expected 'structured' or 'dense'."
            )

        logging.info(
            "Using compressed sensing: backend=%s, m=%d, n=%d, "
            "ratio=%.6f, seed=%d.",
            self.backend,
            self.m,
            self.n,
            self.m_ratio,
            self.operator_seed,
        )

    def set_noise_model(
        self,
        sigma: Union[torch.Tensor, float] = None,
        **kwargs,
    ):
        if sigma is not None:
            sigma = (
                sigma.to(self.device)
                if torch.is_tensor(sigma)
                else torch.tensor(sigma).to(self.device)
            )
            self.noise_model.sigma = sigma

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        y = self.forward_model.A(x, **kwargs)

        return y.reshape(
            x.shape[0],
            1,
            1,
            self.m,
        )

    def AT(self, y: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(
            y,
            **kwargs,
        )

    def A_adjoint(
        self,
        y: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.forward_model.A_adjoint(
            y,
            **kwargs,
        )

    def __call__(self, x, **kwargs):
        if hasattr(self, "noise_model"):
            return self.noise_model(
                self.A(x, **kwargs),
                **kwargs,
            )
        else:
            raise ValueError(
                "The noise model is not defined to simulate "
                "the noisy observation y."
            )


@register_physics_model(name="demosaicing")
class Demosaicing(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        self.chls = cfg.data.im_channels
        self.im_size = cfg.data.im_size
        
        self.forward_model = dinv.physics.Demosaicing(
            img_size=(self.chls, self.im_size, self.im_size),
            device=self.device,
            noise_model=self.noise_model
        ).to(self.device)

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A(x)
    
    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(x)
    
    def __call__(self, x, **kwargs):
        if hasattr(self, "noise_model"):
            return self.noise_model(self.A(x, **kwargs), **kwargs)
        else:
            raise ValueError(f"The noise model is not defined to simulate the noisy observation y.")

@register_physics_model(name="identity")
class Identity(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)

    def get_forward_model(self, x: torch.Tensor):
        return lambda x: x
    
    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if "weight" in kwargs:
            weight = kwargs.get("weight")
            if weight is None:
                print("This is a warming message. The weight you provided is None. It will set to 1.")
                weight=1.0
        else:
            weight=1.0

        weight = weight * torch.ones_like(x)
        return x * weight
    
    def AT(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if "weight" in kwargs:
            weight = kwargs.get("weight")
            if weight is None:
                print("This is a warming message. The weight you provided is None. It will set to 1.")
                weight=1.0
        else:
            weight=1.0

        weight = weight * torch.ones_like(x)
        return x * weight
    


@register_physics_model(name="fast_mri")
class FastMRI(PhysicsModels):
    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        # Additional initialization for fast MRI if needed
        self.device = device
        self.cfg = cfg

        # noise model
        self.noise_model = get_noise_model(name=cfg.problems.noise_type, cfg=self.cfg, device=self.device)

        # set physics model
        chls=self.cfg.data.im_channels
        im_size=self.cfg.data.im_size
        physics_generator = dinv.physics.generator.GaussianMaskGenerator(
            img_size=im_size, acceleration=4, rng=self.cfg.problems.rng, device=device
        )
        self.mri_mask = physics_generator.step()["mask"]

        self.forward_model = dinv.physics.MRI(mask=self.mri_mask, img_size=im_size, device=device)
        self.noise_model = None
        
      

    def set_noise_model(self, sigma:Union[torch.Tensor, float] = None, **kwargs):
        """
        Docstring for set_noise_model
        
        :param sigma (Union[torch.Tensor, float]): Description
        :param kwargs: Description
        """
        if sigma is not None:
            sigma = sigma.to(self.device) if torch.is_tensor(sigma) else torch.tensor(sigma).to(self.device)

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A(x, **kwargs)
    
    def A_adjoint(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.forward_model.A_adjoint(x, **kwargs)
    
    def __call__(self, x, **kwargs):
        return super().__call__(x, **kwargs)
        
    
    
@register_physics_model(name="jpeg")
class JPEG(PhysicsModels):
    """UD2M JPEG observations with Gaussian noise BEFORE quantization.

    A/__call__ generate JPEG(x + noise), so existing observation-creation
    call sites need no changes. compress() is the noiseless JPEG round trip.
    linearized exposes the rounding-relaxed operator and its true adjoint
    for BAM/RAM. A_adjoint/AT provide this same linearized backprojection.
    problems.sigma_JPEG is measured on [0, 1], as in UD2M's experiment config.
    """

    def __init__(self, cfg: OmegaConf, device: torch.device):
        super().__init__(cfg, device)
        from src.v2.physics.jpeg import JPEGCodec

        self.quality = cfg.problems.get("jpeg_quality", 10)
        self.codec = JPEGCodec(self.quality).to(device)
        if cfg.data.im_channels != 3 or self.H % 16 or self.W % 16:
            raise ValueError("JPEG requires RGB images with dimensions divisible by 16.")
        self.scaled_images = bool(cfg.data.get("im_transform", True))
        sigma = cfg.problems.get("sigma_JPEG", 0.01)
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not np.isfinite(sigma) or sigma < 0:
            raise ValueError("problems.sigma_JPEG must be a nonnegative finite scalar.")
        self.noise_model = get_noise_model("gaussian", cfg, device=device)
        self.noise_model.sigma = sigma * (2 if self.scaled_images else 1)
        self.forward_model = dinv.physics.LinearPhysics(
            A=self.codec.linear, A_adjoint=self.codec.adjoint, device=device,
        ).to(device)
        self.linearized = self.forward_model

    def compress(self, x: torch.Tensor) -> torch.Tensor:
        codec_input = x if self.scaled_images else 2 * x - 1
        result = self.codec(codec_input)
        return result if self.scaled_images else (result + 1) / 2

    def A(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.compress(self.noise_model(x, **kwargs))

    def __call__(self, x, **kwargs):
        return self.A(x, **kwargs)
