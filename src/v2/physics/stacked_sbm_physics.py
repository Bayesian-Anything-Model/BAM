import deepinv as dinv
import torch
import torch.nn as nn
from abc import ABC
from omegaconf import DictConfig
from src.v2.physics.forward_models import PhysicsModels


class DDNoise(ABC):
    def __init__(self, scheduler=None, device="cpu"):
        self.scheduler = scheduler
        self.device = device

    def set_noise_model(self, *args, **kwargs):
        return None

    def forward(self, x: torch.Tensor, *args, **kwargs):
        return x

    def A(self, x: torch.Tensor, **kwargs):
        return x

    def A_adjoint(self, x: torch.Tensor, **kwargs):
        return x

    def update_parameters(self, **kwargs):
        return None


class RAMNoiseModel(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.sigma = 1.0e-3
        self.gain = 1.0e-3


class StackedJointPhysics(dinv.physics.StackedLinearPhysics):
    def __init__(self, physics: PhysicsModels, cfg: DictConfig, device="cpu", **kwargs):
        # JPEG observations are nonlinear; RAM uses its rounding-relaxed map.
        linear_physics = getattr(physics, "linearized", physics)
        noise_physics = DDNoise(device=device)
        super().__init__([linear_physics, noise_physics])
        self.physics = linear_physics
        self.noise_physics = noise_physics

        self.cfg = cfg
        self.device = device
        self.noise_model = RAMNoiseModel(device=device)
        self.t = None
        self.s = None
        self.x_shape = None
        self.used_yt = self.cfg.data.get("used_yt", True)

        self._x_scale = None
        self._y_scale = None
        self._x_obs_scale = None
        self._y_obs_scale = None
        self._x_op_scale = None
        self._y_op_scale = None
        self._sigma_op = None
        self.use_realign_prox = True

    def _conditioning_cfg(self):
        return self.cfg.get("conditioning", {})

    def _cfg_float(self, name: str, default: float) -> float:
        return float(self._conditioning_cfg().get(name, default))

    def _as_scale(self, value, ref: torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(value):
            value = value.to(device=ref.device, dtype=ref.dtype)
        else:
            value = torch.tensor(value, device=ref.device, dtype=ref.dtype)
        while value.ndim < ref.ndim:
            value = value.unsqueeze(-1)
        if value.shape[0] == 1 and ref.shape[0] != 1:
            value = value.repeat(ref.shape[0], *[1] * (ref.ndim - 1))
        return value

    def _to_time_vector(self, t) -> torch.Tensor:
        if torch.is_tensor(t):
            t = t.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.tensor(t, device=self.device, dtype=torch.float32)
        if t.ndim == 0:
            return t.reshape(1)
        return t.reshape(t.shape[0], -1)[:, 0]

    def _batch_values(self, value, ref: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(value):
            value = torch.tensor(value, device=ref.device, dtype=ref.dtype)
        else:
            value = value.to(device=ref.device, dtype=ref.dtype)
        if value.ndim == 0:
            value = value.reshape(1)
        else:
            value = value.reshape(value.shape[0], -1)[:, 0]
        if value.shape[0] == 1 and ref.shape[0] != 1:
            value = value.repeat(ref.shape[0])
        return value

    def _normalization_scales_at(self, t):
        mode = self._conditioning_cfg().get("input_normalization", "fixed")
        eps = self._cfg_float("normalization_eps", 1.0e-6)
        sigma_data = float(self.cfg.diffusion.sigma_data)
        tt = self._to_time_vector(t)

        if mode == "fixed":
            x_scale = torch.full_like(tt, self._cfg_float("x_input_scale", sigma_data) + eps)
            y_scale = torch.full_like(tt, self._cfg_float("y_input_scale", sigma_data) + eps)
            return x_scale, y_scale

        if mode == "time_dependent":
            x_data_scale = self._cfg_float("x_data_scale", 1.0)
            x_noise_scale = self._cfg_float("x_noise_scale", sigma_data)
            y_data_scale = self._cfg_float("y_data_scale", 1.0)
            a_y, b_y = self._si_y_coeffs_at(tt)
            x_scale = torch.sqrt(((1.0 - tt) * x_data_scale) ** 2 + (tt * x_noise_scale) ** 2 + eps)
            y_scale = torch.sqrt((a_y * y_data_scale) ** 2 + b_y ** 2 + eps)
            return x_scale, y_scale

        if mode in ["none", None]:
            return torch.ones_like(tt), torch.ones_like(tt)

        raise ValueError(f"Unknown conditioning.input_normalization={mode}")

    def _si_y_coeffs_at(self, t):
        tt = self._to_time_vector(t)
        sigma_data = float(self.cfg.diffusion.sigma_data)
        y_signal_min = self._cfg_float("y_signal_min", 1.0)
        y_noise_max = self._conditioning_cfg().get("y_noise_max", None)
        if y_noise_max is None:
            y_noise_max = self._cfg_float("y_noise_fraction", 1.0) * sigma_data
        else:
            y_noise_max = float(y_noise_max)
        a_y = 1.0 - (1.0 - y_signal_min) * tt
        b_y = y_noise_max * tt
        return a_y, b_y

    def _si_x_coeffs_at(self, t):
        tt = self._to_time_vector(t)
        sigma_data = float(self.cfg.diffusion.sigma_data)
        x_noise_scale = self._cfg_float("x_noise_scale", sigma_data)
        a_x = 1.0 - tt
        b_x = x_noise_scale * tt
        return a_x, b_x

    def _combine_noise_levels(self, x_level: torch.Tensor, y_level: torch.Tensor) -> torch.Tensor:
        mode = str(self._conditioning_cfg().get("ram_noise_level", "rms")).lower()
        if mode == "x":
            level = x_level
        elif mode == "y":
            level = y_level
        elif mode == "max":
            level = torch.maximum(x_level, y_level)
        elif mode == "min":
            level = torch.minimum(x_level, y_level)
        elif mode == "mean":
            level = 0.5 * (x_level + y_level)
        elif mode == "rms":
            level = torch.sqrt(0.5 * (x_level.square() + y_level.square()))
        else:
            raise ValueError(f"Unknown conditioning.ram_noise_level={mode}")
        return level

    def _si_stacked_factors_at(self, t, x_scale, y_scale):
        eps = self._cfg_float("normalization_eps", 1.0e-6)
        tt = self._to_time_vector(t)
        x_vec = self._batch_values(x_scale, torch.empty((tt.numel(), 1), device=tt.device, dtype=tt.dtype))
        y_vec = self._batch_values(y_scale, torch.empty((tt.numel(), 1), device=tt.device, dtype=tt.dtype))

        a_x, b_x = self._si_x_coeffs_at(tt)
        a_y, b_y = self._si_y_coeffs_at(tt)

        sigma_x = b_x / x_vec.clamp_min(eps)
        sigma_y = b_y / y_vec.clamp_min(eps)
        sigma_op = self._combine_noise_levels(sigma_x, sigma_y).clamp_min(eps)

        x_obs_scale = sigma_op / sigma_x.clamp_min(eps)
        y_obs_scale = sigma_op / sigma_y.clamp_min(eps)
        x_op_scale = x_obs_scale * a_x
        y_op_scale = y_obs_scale * a_y
        return x_obs_scale, y_obs_scale, x_op_scale, y_op_scale, sigma_op

    def _ram_noise_level(self, t):
        tt = self._to_time_vector(t)
        x_scale, y_scale = self._normalization_scales_at(tt)
        _, _, _, _, sigma_op = self._si_stacked_factors_at(tt, x_scale, y_scale)
        return sigma_op.clamp_min(1.0e-3)

    def _ram_noise_scalar(self, t: torch.Tensor) -> torch.Tensor:
        level = self._ram_noise_level(t).detach().reshape(-1)
        reduce_mode = str(self._conditioning_cfg().get("ram_noise_reduce", "mean")).lower()

        if reduce_mode == "first":
            value = level[:1]
        elif reduce_mode == "max":
            value = level.max().reshape(1)
        elif reduce_mode == "mean":
            value = level.mean().reshape(1)
        else:
            raise ValueError(f"Unknown conditioning.ram_noise_reduce={reduce_mode}")

        return value.clamp_min(1.0e-3)

    def set_noise_model(self, t: torch.Tensor, s: torch.Tensor = None, x_shape: torch.Size = None, **kwargs):
        if s is None:
            s = t
        self.t = t
        self.s = s
        self.x_shape = x_shape
        self.noise_model.sigma = float(self._ram_noise_scalar(t).detach().cpu().item())
        self.noise_model.gain = float(self._ram_noise_scalar(s).detach().cpu().item())
        self.op_sigma = self.noise_model.sigma
        return None

    def set_sigma_y(self):
        if hasattr(self.physics, "noise_model") and hasattr(self.cfg, "noise"):
            sigma_y = self.cfg.noise.sigma_y
            sigma_y = torch.tensor(sigma_y, device=self.device) if not torch.is_tensor(sigma_y) else sigma_y.to(self.device)
            self.physics.noise_model.sigma = sigma_y

    def update_parameters(self, **kwargs):
        if "t" in kwargs:
            self.set_noise_model(kwargs["t"], kwargs.get("s", kwargs["t"]), kwargs.get("x_shape", self.x_shape))
        return super().update_parameters(**kwargs)

    def _compute_scales(self, y: torch.Tensor, xt: torch.Tensor, t: torch.Tensor):
        mode = self._conditioning_cfg().get("input_normalization", "fixed")
        if mode in ["fixed", "time_dependent"]:
            x_vec, y_vec = self._normalization_scales_at(t)
            return self._as_scale(x_vec, xt), self._as_scale(y_vec, y)
        if mode in ["none", None]:
            return self._as_scale(1.0, xt), self._as_scale(1.0, y)
        raise ValueError(f"Unknown conditioning.input_normalization={mode}")

    def _set_active_factors(self, t, x_scale, y_scale):
        x_vec = self._batch_values(x_scale, x_scale)
        y_vec = self._batch_values(y_scale, y_scale)
        x_obs, y_obs, x_op, y_op, sigma_op = self._si_stacked_factors_at(t, x_vec, y_vec)
        self._x_obs_scale = x_obs
        self._y_obs_scale = y_obs
        self._x_op_scale = x_op
        self._y_op_scale = y_op
        self._sigma_op = sigma_op

    def _active_scales(self, x_ref: torch.Tensor, y_ref: torch.Tensor = None):
        if self._x_scale is None or self._y_scale is None:
            mode = self._conditioning_cfg().get("input_normalization", "fixed")
            if mode == "time_dependent":
                raise RuntimeError("Call forward(...) before A or A_adjoint with time-dependent normalization.")
            if y_ref is None:
                y_ref = self.physics.A(x_ref)
            t = self.t if self.t is not None else 0.0
            self._x_scale, self._y_scale = self._compute_scales(y_ref, x_ref, t)
            self._set_active_factors(t, self._x_scale, self._y_scale)
        y_ref = x_ref if y_ref is None else y_ref
        return self._as_scale(self._x_scale, x_ref), self._as_scale(self._y_scale, y_ref)

    def _active_factor(self, name: str, ref: torch.Tensor) -> torch.Tensor:
        value = getattr(self, name)
        if value is None:
            self._active_scales(ref)
            value = getattr(self, name)
        return self._as_scale(value, ref)

    def get_original_measurement(self, stacked_y):
        r"""
        Recover the measurement tensor passed to :meth:`forward` before it was
        normalized and inserted into the stacked observation.

        The first stacked component is

            y_stacked = y_obs_scale * y / y_scale.

        This helper inverts that transformation so modules that should use the
        physical measurement operator can receive the matching, unstacked
        measurement tensor.

        :param stacked_y: stacked observation returned by ``forward``.
        :returns torch.Tensor: original, unstacked measurement tensor.
        """
        if not isinstance(stacked_y, (dinv.utils.TensorList, list, tuple)):
            # Preserve standard RAM behaviour when the input is not stacked.
            return stacked_y
        y_component = stacked_y[0]

        if self._y_scale is None or self._y_obs_scale is None:
            raise RuntimeError(
                "The stacked measurement can only be unwrapped after "
                "StackedJointPhysics.forward(...) has set the active scales."
            )

        eps = self._cfg_float("normalization_eps", 1.0e-6)
        y_scale = self._as_scale(self._y_scale, y_component)
        y_obs_scale = self._as_scale(self._y_obs_scale, y_component)
        return y_component * y_scale / y_obs_scale.clamp_min(eps)

    def A(self, x, **kwargs):
        x_scale, _ = self._active_scales(x)
        y0_phys = self.physics.A(x * x_scale, **kwargs)
        _, y_scale = self._active_scales(x, y0_phys)
        y_op = self._active_factor("_y_op_scale", y0_phys)
        x_op = self._active_factor("_x_op_scale", x)
        return dinv.utils.TensorList([y_op * (y0_phys / y_scale), x_op * x])

    def A_adjoint(self, y, **kwargs) -> torch.Tensor:
        y0, y1 = y
        x_scale, y_scale = self._active_scales(y1, y0)
        y_op_y = self._active_factor("_y_op_scale", y0)
        x_op_x = self._active_factor("_x_op_scale", y1)
        ratio = self._as_scale(self._batch_values(x_scale, y1) / self._batch_values(y_scale, y1), y1)
        return self.physics.A_adjoint(y0 * y_op_y, **kwargs) * ratio + x_op_x * y1

    def set_hyper_parameters(self, t, **kwargs):
        self.t = t
        return {}

    def prox_l2(self, z, y, gamma, *args, **kwargs):
        if not getattr(self, "use_realign_prox", True):
            return z
        return super().prox_l2(z, y, gamma, *args, **kwargs)

    def forward(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
        xt: torch.Tensor,
        x_shape: torch.Size,
        s: torch.Tensor = None,
        **kwargs,
    ) -> dinv.utils.TensorList:
        self._x_scale, self._y_scale = self._compute_scales(y, xt, t)
        self._set_active_factors(t, self._x_scale, self._y_scale)
        self.set_noise_model(t=t, s=s, x_shape=x_shape)
        y_obs = self._as_scale(self._y_obs_scale, y)
        x_obs = self._as_scale(self._x_obs_scale, xt)
        return dinv.utils.TensorList([y_obs * y / self._y_scale, x_obs * xt / self._x_scale])

    def __call__(self, **kwargs):
        return self.forward(**kwargs)

    def get_noisy_y(self, y: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        return y
