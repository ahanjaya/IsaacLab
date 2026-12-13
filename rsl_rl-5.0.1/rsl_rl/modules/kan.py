# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class KANLinear(nn.Module):
    """Kolmogorov-Arnold layer with learnable B-spline activations on every edge.

    Each edge ``(i -> j)`` computes ``phi_ij(x_i) = w_b * b(x_i) + w_s * spline_ij(x_i)``, where ``b`` is a fixed
    base activation (residual path) and ``spline_ij`` is a learnable B-spline on a fixed uniform grid. Outputs are
    summed over inputs. Inputs outside ``grid_range`` are handled by the base path only (spline bases vanish there).

    The implementation follows "efficient-kan" (https://github.com/Blealtan/efficient-kan) and only uses elementary
    tensor ops so that it is compatible with TorchScript and ONNX export.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] | list[float] = (-2.0, 2.0),
        base_activation: str = "swish",
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
    ) -> None:
        """Initialize the KAN layer.

        Args:
            in_features: Dimension of the input.
            out_features: Dimension of the output.
            grid_size: Number of grid intervals of the B-splines.
            spline_order: Order of the B-splines (3 = cubic).
            grid_range: Input range covered by the spline grid.
            base_activation: Activation function of the residual base path.
            scale_noise: Scale of the random initialization of the spline coefficients.
            scale_base: Scale of the initialization of the base weights.
            scale_spline: Initial value of the per-edge spline scale.
        """
        super().__init__()
        if grid_size < 1 or spline_order < 0:
            raise ValueError(f"Invalid KAN grid: grid_size={grid_size}, spline_order={spline_order}.")
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Uniform knot vector extended by `spline_order` knots on each side, shared shape (in_features, num_knots)
        h = (grid_range[1] - grid_range[0]) / grid_size
        knots = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + grid_range[0]
        self.register_buffer("grid", knots.expand(in_features, -1).contiguous())

        self.base_activation = resolve_nn_activation(base_activation)
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.reset_parameters()

    def extra_repr(self) -> str:
        """Return the layer dimensions and grid settings for printing."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, grid_size={self.grid_size},"
            f" spline_order={self.spline_order}"
        )

    def reset_parameters(self) -> None:
        """Initialize base weights (Kaiming), small random spline coefficients and spline scales."""
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        nn.init.uniform_(self.spline_weight, -self.scale_noise / self.grid_size, self.scale_noise / self.grid_size)
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the B-spline bases of shape (batch, in_features, grid_size + spline_order) for input (batch, in)."""
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - grid[:, : -(k + 1)]) / (grid[:, k:-1] - grid[:, : -(k + 1)]) * bases[:, :, :-1] + (
                grid[:, k + 1 :] - x
            ) / (grid[:, k + 1 :] - grid[:, 1:(-k)]) * bases[:, :, 1:]
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the KAN layer. Supports arbitrary leading batch dimensions."""
        batch_shape = x.shape[:-1]
        x = x.reshape(-1, self.in_features)
        base_output = nn.functional.linear(self.base_activation(x), self.base_weight)
        scaled_spline_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_output = nn.functional.linear(
            self.b_splines(x).reshape(x.shape[0], -1), scaled_spline_weight.reshape(self.out_features, -1)
        )
        out = base_output + spline_output
        out_shape = list(batch_shape)
        out_shape.append(self.out_features)
        return out.reshape(out_shape)


class KAN(nn.Sequential):
    """Kolmogorov-Arnold Network: a stack of :class:`KANLinear` layers.

    Unlike an MLP, no fixed activation is inserted between layers; the non-linearity is learned on every edge.
    As for the :class:`~rsl_rl.modules.MLP`, hidden dimensions of ``-1`` are inferred from the input dimension.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        base_activation: str = "swish",
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] | list[float] = (-2.0, 2.0),
    ) -> None:
        """Initialize the KAN.

        Args:
            input_dim: Dimension of the input.
            output_dim: Dimension of the output.
            hidden_dims: Dimensions of the hidden layers. A value of ``-1`` indicates that the dimension should be
                inferred from the input dimension.
            base_activation: Activation function of the residual base path of every KAN layer.
            grid_size: Number of grid intervals of the B-splines.
            spline_order: Order of the B-splines.
            grid_range: Input range covered by the spline grid.
        """
        super().__init__()
        dims = [input_dim] + [input_dim if dim == -1 else dim for dim in hidden_dims] + [output_dim]
        for idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            self.add_module(
                f"{idx}",
                KANLinear(
                    in_dim,
                    out_dim,
                    grid_size=grid_size,
                    spline_order=spline_order,
                    grid_range=grid_range,
                    base_activation=base_activation,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the KAN."""
        for layer in self:
            x = layer(x)
        return x
