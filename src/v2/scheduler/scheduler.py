import torch
from omegaconf import DictConfig
from typing import Union
import numpy as np
from abc import ABC


class SIScheduler(ABC):
    """
    Stochastic-interpolant scheduler with the convention

        t = 0 : data
        t = 1 : noise

    The image interpolant is

        x_t = (1 - t) x_data + t x_noise,
        x_noise = sigma_data * eps.

    The conditioning interpolant is a partial corruption path

        y_t = a_y(t) y_data + b_y(t) eps_y,

    where a_y(1) can be strictly positive. This replaces the old TrigFlow
    gamma mechanism without using sin/cos geometry in the model input.
    """

    def __init__(self, cfg: DictConfig, device: torch.device = "cpu"):
        self.device = device
        self.cfg = cfg
        self.sigma_data = float(self.cfg.diffusion.sigma_data)
        self.num_timesteps = int(self.cfg.diffusion.num_timesteps)
        self.skip_type = self.cfg.diffusion.get("skip_type", "uniform")
        self.t_min = float(self.cfg.diffusion.get("t_min", 0.0))
        self.t_max = float(self.cfg.diffusion.get("t_max", 1.0))
        self.t_eps = float(self.cfg.diffusion.get("t_eps", 1.0e-4))
        self.sequence_ts = self.sampling_timesteps()

    # ------------------------------------------------------------------
    # Shape helpers
    # ------------------------------------------------------------------
    def timestep_x_shape(self, timestep: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        while timestep.ndim < len(x_shape):
            timestep = timestep.unsqueeze(-1)
        if timestep.shape[0] != x_shape[0]:
            timestep = timestep.repeat(x_shape[0], *[1] * (len(x_shape) - 1))
        return timestep

    def _expand_time_like(self, timestep: Union[torch.Tensor, int, float], ref: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor(timestep, device=ref.device, dtype=ref.dtype)
        timestep = timestep.to(device=ref.device, dtype=ref.dtype)
        while timestep.ndim < ref.ndim:
            timestep = timestep.unsqueeze(-1)
        if timestep.shape[0] == 1 and ref.shape[0] != 1:
            timestep = timestep.repeat(ref.shape[0], *[1] * (ref.ndim - 1))
        return timestep

    # ------------------------------------------------------------------
    # Stochastic-interpolant coefficients for x.
    # ------------------------------------------------------------------
    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return 1.0 - t

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def alpha_dot(self, t: torch.Tensor) -> torch.Tensor:
        return -torch.ones_like(t)

    def beta_dot(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)

    # ------------------------------------------------------------------
    # Conditioning corruption coefficients for y.
    # ------------------------------------------------------------------
    def _conditioning_cfg(self):
        return self.cfg.get("conditioning", {})

    def y_signal_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """
        a_y(t), with a_y(0)=1 and a_y(1)=y_signal_min.
        """
        cond_cfg = self._conditioning_cfg()
        y_signal_min = float(cond_cfg.get("y_signal_min", 1.0))
        return 1.0 - (1.0 - y_signal_min) * t

    def y_noise_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """
        b_y(t), with b_y(0)=0 and b_y(1)=y_noise_max.
        """
        cond_cfg = self._conditioning_cfg()
        y_noise_max = cond_cfg.get("y_noise_max", None)
        if y_noise_max is None:
            y_noise_fraction = float(cond_cfg.get("y_noise_fraction", 1.0))
            y_noise_max = y_noise_fraction * self.sigma_data
        else:
            y_noise_max = float(y_noise_max)
        return y_noise_max * t

    # ------------------------------------------------------------------
    # Sampling utilities
    # ------------------------------------------------------------------
    def sample_timestep(self, x_shape: torch.Size = None) -> torch.Tensor:
        """
        Sample t in (0, 1]. We avoid exactly zero because the diagonal target
        is already trivial at the data endpoint.
        """
        low = max(self.t_min + self.t_eps, 0.0)
        high = self.t_max
        timestep = low + (high - low) * torch.rand(1, 1, device=self.device)
        if x_shape is not None:
            timestep = self.timestep_x_shape(timestep, x_shape)
        else:
            timestep = timestep.reshape(-1)
        return timestep

    def sample_xt(
        self,
        x_start: torch.Tensor,
        timestep: torch.Tensor,
        noise: torch.Tensor | None = None,
        flag: bool = False,
    ):
        """
        Image SI path with convention t=0 data and t=1 noise.

        Args:
            x_start: clean data x_data.
            timestep: interpolation time.
            noise: standard normal epsilon, same shape as x_start.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        x_data = x_start
        x_noise = noise * self.sigma_data
        t = self._expand_time_like(timestep, x_start)
        x_t = self.alpha(t) * x_data + self.beta(t) * x_noise
        return x_t, noise

    def sample_yt(
        self,
        timestep: torch.Tensor,
        y: torch.Tensor = None,
        Ax: torch.Tensor = None,
        noise_y: torch.Tensor | None = None,
        mode: str = "train",
    ) -> torch.Tensor:
        """
        Partial corruption path for the conditioning variable.

        Training:
            y_data = Ax.

        Evaluation/inference:
            y_data = observed y.

        The endpoint at t=1 is not necessarily pure noise:
            y_1 = y_signal_min * y_data + y_noise_max * eps_y.
        """
        y_data = Ax if mode == "train" else y
        if y_data is None:
            raise ValueError("Need Ax in train mode or y in eval/inference mode.")
        if noise_y is None:
            noise_y = torch.randn_like(y_data)
        t = self._expand_time_like(timestep, y_data)
        return self.y_signal_coeff(t) * y_data + self.y_noise_coeff(t) * noise_y

    def get_velocity(self, timesteps, **kwargs):
        """
        Diagonal SI target dI_t/dt for the image path.

        For x_t = (1-t) x_data + t x_noise:
            dI_t/dt = x_noise - x_data.
        """
        if kwargs.get("x_start") is None or kwargs.get("noise") is None:
            raise ValueError("get_velocity requires x_start and noise.")
        x_data = kwargs["x_start"]
        x_noise = kwargs["noise"] * self.sigma_data
        return x_noise - x_data

    def integrate_velocity(
        self,
        state: torch.Tensor,
        F_theta: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
        style: str = "euler",
    ) -> torch.Tensor:
        """
        Flow-map parameterization:
            X_{s,t}(x_s) = x_s + (t-s) v_{s,t}(x_s).
        """
        if style != "euler":
            raise ValueError("SIScheduler only supports style='euler'.")
        delta = self._expand_time_like(end - start, state)
        return state + delta * F_theta

    # ------------------------------------------------------------------
    # Timesteps for sampling/evaluation.
    # ------------------------------------------------------------------
    def sampling_timesteps(self, num_iters: int = None):
        steps = self.num_timesteps if num_iters is None else int(num_iters)
        timesteps = torch.linspace(self.t_min, self.t_max, steps, device=self.device)

        if num_iters is None:
            return timesteps

        if self.skip_type == "uniform":
            seq = list(range(steps - 1, -1, -1))
        elif self.skip_type == "quad":
            raw = np.square(np.linspace(0, np.sqrt(max(steps - 1, 1)), steps))
            seq = sorted(set(int(round(v)) for v in raw), reverse=True)
            if seq[0] != steps - 1:
                seq.insert(0, steps - 1)
            if seq[-1] != 0:
                seq.append(0)
        else:
            raise ValueError(f"Unknown skip_type={self.skip_type}")

        return timesteps, seq

    # ------------------------------------------------------------------
    # Deprecated TrigFlow API safeguards.
    # ------------------------------------------------------------------
    def get_gamma(self):
        raise RuntimeError("GAMMA is deprecated. Use conditioning.y_signal_min/y_noise_max instead.")

    def get_x_start_from_F_theta(self, *args, **kwargs):
        raise RuntimeError("TrigFlow clean reconstruction is deprecated. Use X_{t,0}(x_t)=x_t-t*v_{t,0}(x_t).")

    def get_x_start_from_v_theta(self, *args, **kwargs):
        raise RuntimeError("TrigFlow clean reconstruction is deprecated. Use the SI flow-map parameterization.")

    def get_v_from_x_start(self, *args, **kwargs):
        raise RuntimeError("TrigFlow velocity target is deprecated. Use get_velocity(...).")


# Backward-compatible alias while the rest of the codebase is renamed.
TrigoScheduler = SIScheduler
