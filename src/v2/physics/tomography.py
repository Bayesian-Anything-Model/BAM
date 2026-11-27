"""DeepInv CT with exact linear derivatives for BAM's double-backward JVP.

PyTorch grid_sample has no second derivative. For fixed acquisition geometry,
the projection is linear: its derivative is A and its transpose is A*. Pairing
the two autograd functions preserves those derivatives at every order without
differentiating the interpolation grid or approximating the adjoint with FBP.
"""
import deepinv as dinv
import torch


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, operator):
        ctx.operator = operator
        return operator._project(x)

    @staticmethod
    def backward(ctx, grad):
        return _Backprojection.apply(grad, ctx.operator), None


# class _Backprojection(torch.autograd.Function):
#     @staticmethod
#     def forward(ctx, y, operator):
#         ctx.operator = operator
#         # Compute the true transpose of DeepInv's discretized Radon transform.
#         # The enclosing custom Function supplies gradients with respect to y.
#         with torch.enable_grad():
#             x = y.new_zeros(y.shape[0], y.shape[1], operator.img_width, operator.img_width, requires_grad=True)
#             return torch.autograd.grad(operator._project(x), x, y, create_graph=False)[0]

#     @staticmethod
#     def backward(ctx, grad):
#         return _Projection.apply(grad, ctx.operator), None

class _Backprojection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, operator):
        ctx.operator = operator

        with torch.inference_mode(False), torch.enable_grad():
            x = y.new_zeros(
                y.shape[0],
                y.shape[1],
                operator.img_width,
                operator.img_width,
                requires_grad=True,
            )

            Ax = operator._project(x)

            return torch.autograd.grad(
                Ax,
                x,
                y,
                create_graph=False,
            )[0]

    @staticmethod
    def backward(ctx, grad):
        return _Projection.apply(grad, ctx.operator), None


class DifferentiableTomography(dinv.physics.Tomography):
    def _project(self, x):
        return super().A(x)

    def A(self, x, **kwargs):
        return _Projection.apply(x, self)

    def A_adjoint(self, y, **kwargs):
        return _Backprojection.apply(y, self)
