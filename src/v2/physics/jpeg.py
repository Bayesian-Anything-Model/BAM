"""UD2M-compatible JPEG round trip and its rounding-relaxed linear operator.

Reference: https://github.com/charles-kmc/UD2M/blob/main/physics/jpeg.py
Uses 8x8 orthonormal DCT, standard quantization tables, point-sampled 4:2:0
chroma and nearest-neighbor chroma reconstruction. No pixel clipping is added.
The linear operator replaces coefficient rounding by the identity; the DCT
and quantization scales then cancel. It retains the color/chroma transforms.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


class JPEGCodec(nn.Module):
    def __init__(self, quality=10):
        super().__init__()
        if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be an integer from 1 to 100.")
        self.quality = quality
        self.register_buffer("rgb_to_ycbcr", torch.tensor([
            [.299, .587, .114], [-.1687, -.3313, .5], [.5, -.4187, -.0813],
        ]))
        self.register_buffer("ycbcr_to_rgb", torch.tensor([
            [1., -3.68199903e-5, 1.40198758],
            [1., -.344113281, -.714103821],
            [1., 1.77197812, -1.34583413e-4],
        ]))
        pos = torch.arange(8, dtype=torch.float64)
        dct = .5 * torch.cos(math.pi / 8 * pos[:, None] * (pos[None, :] + .5))
        dct[0] /= math.sqrt(2)
        self.register_buffer("dct", dct.float())
        luma = torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ], dtype=torch.float32)
        chroma = torch.tensor([
            [17, 18, 24, 47, 99, 99, 99, 99],
            [18, 21, 26, 66, 99, 99, 99, 99],
            [24, 26, 56, 99, 99, 99, 99, 99],
            [47, 66, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
            [99, 99, 99, 99, 99, 99, 99, 99],
        ], dtype=torch.float32)
        scale = 5000 / quality if quality < 50 else 200 - 2 * quality
        self.register_buffer("q_luma", torch.floor((scale * luma + 50) / 100).clamp(1, 255))
        self.register_buffer("q_chroma", torch.floor((scale * chroma + 50) / 100).clamp(1, 255))

    @staticmethod
    def _check_image(x, block_size=2):
        if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
            raise ValueError("JPEG expects a floating-point BCHW RGB tensor.")
        if any(size <= 0 or size % block_size for size in x.shape[-2:]):
            raise ValueError(f"JPEG image height and width must be multiples of {block_size}.")

    @staticmethod
    def _color(x, matrix):
        return torch.einsum("ij,bjhw->bihw", matrix.to(x), x)

    @staticmethod
    def _upsample(x):
        return x.repeat_interleave(2, -2).repeat_interleave(2, -1)

    def linear(self, x, **kwargs):
        """Rounding-relaxed JPEG Jacobian, without affine pixel offsets."""
        self._check_image(x)
        color = self._color(x, self.rgb_to_ycbcr)
        color = torch.cat([color[:, :1], self._upsample(color[:, 1:, ::2, ::2])], dim=1)
        return self._color(color, self.ycbcr_to_rgb)

    def adjoint(self, y, **kwargs):
        """True transpose of linear(): sum repeated chroma, then zero-insert."""
        self._check_image(y)
        color = self._color(y, self.ycbcr_to_rgb.T)
        chroma = color[:, 1:]
        summed = (chroma[..., ::2, ::2] + chroma[..., ::2, 1::2]
                  + chroma[..., 1::2, ::2] + chroma[..., 1::2, 1::2])
        # Interleave each chroma value with zeros in both spatial dimensions.
        scattered = F.pad(summed[..., None, None], (0, 1, 0, 1))
        scattered = scattered.permute(0, 1, 2, 4, 3, 5).reshape_as(chroma)
        return self._color(torch.cat([color[:, :1], scattered], dim=1), self.rgb_to_ycbcr.T)

    def _roundtrip_plane(self, plane, table, quantize):
        batch, channels, height, width = plane.shape
        blocks = plane.reshape(batch, channels, height // 8, 8, width // 8, 8)
        blocks = blocks.permute(0, 1, 2, 4, 3, 5) - 128
        dct, table = self.dct.to(plane), table.to(plane)
        coefficients = (dct @ blocks @ dct.T) / table
        if quantize:
            coefficients = coefficients.round()
        restored = dct.T @ (coefficients * table) @ dct + 128
        return restored.permute(0, 1, 2, 4, 3, 5).reshape_as(plane)

    def forward(self, x, quantize=True):
        """Compress and decode images in [-1, 1]; preserve UD2M's unclipped output."""
        self._check_image(x, block_size=16)
        # JPEG arithmetic stays float32 under AMP; retain float64 when requested.
        with torch.autocast(device_type=x.device.type, enabled=False):
            work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            color = self._color((work + 1) / 2 * 255, self.rgb_to_ycbcr)
            luma = self._roundtrip_plane(color[:, :1], self.q_luma, quantize)
            chroma = self._roundtrip_plane(color[:, 1:, ::2, ::2] + 128, self.q_chroma, quantize)
            rgb = self._color(torch.cat([luma, self._upsample(chroma - 128)], dim=1), self.ycbcr_to_rgb)
            return (rgb / 255 * 2 - 1).to(x.dtype)
