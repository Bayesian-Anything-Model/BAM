"""Per-image kernel selection without changing a blur during reconstruction."""

from contextlib import contextmanager

import deepinv as dinv


class BatchBlurFFT(dinv.physics.BlurFFT):
    @contextmanager
    def select_batch(self, index):
        """Select matching spectral buffers for original RAM's micro-batches."""
        buffers = {name: getattr(self, name) for name in ("filter", "angle", "mask")}
        try:
            if self.filter.shape[0] != 1:
                if not 0 <= index < self.filter.shape[0]:
                    raise IndexError(index)
                for name, value in buffers.items():
                    setattr(self, name, value[index:index + 1])
            yield self
        finally:
            for name, value in buffers.items():
                setattr(self, name, value)
