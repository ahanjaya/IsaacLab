# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from tensordict import TensorDict

from rsl_rl.modules import KAN
from rsl_rl.modules.distribution import HeteroscedasticGaussianDistribution

from .mlp_model import MLPModel


class KANModel(MLPModel):
    """KAN-based neural model.

    Same as :class:`MLPModel` (observation selection, normalization, output distribution, JIT/ONNX export), but the
    MLP head is replaced by a Kolmogorov-Arnold Network. The network is stored in ``self.mlp`` so that code relying on
    that attribute (e.g., L2C2 regularization in PPO and policy export) works unchanged.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (64, 64),
        activation: str = "swish",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] | list[float] = (-2.0, 2.0),
    ) -> None:
        """Initialize the KAN-based model.

        Args:
            obs: Observation Dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model (e.g., "actor" or "critic").
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of the KAN.
            activation: Base (residual) activation function of the KAN layers.
            obs_normalization: Whether to normalize the observations before feeding them to the KAN.
            distribution_cfg: Configuration dictionary for the output distribution. If provided, the model outputs
                stochastic values sampled from the distribution.
            grid_size: Number of grid intervals of the B-splines.
            spline_order: Order of the B-splines.
            grid_range: Input range covered by the spline grid. Should match the scale of the (normalized) inputs.
        """
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        if isinstance(self.distribution, HeteroscedasticGaussianDistribution):
            raise ValueError("KANModel does not support the HeteroscedasticGaussianDistribution.")

        # Replace the MLP head built by the parent class with a KAN
        kan_output_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = KAN(
            self._get_latent_dim(),
            kan_output_dim,
            hidden_dims,
            base_activation=activation,
            grid_size=grid_size,
            spline_order=spline_order,
            grid_range=grid_range,
        )
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)
