# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""AdEMAMix (arXiv 2409.03137) with bitsandbytes' update rule; weight decay is left to the trainer."""

import math

import mlx.core as mx
import mlx.optimizers as optim

__all__ = ["AdEMAMix"]


class AdEMAMix(optim.Optimizer):
    def __init__(
        self,
        learning_rate,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        eps = 1e-8,
        t_alpha = None,
        t_beta3 = None,
    ):
        super().__init__()
        for index, beta in enumerate(betas):
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"Unsloth: AdEMAMix beta{index + 1} must be in [0, 1), got {beta}.")
        for name, value in (("t_alpha", t_alpha), ("t_beta3", t_beta3)):
            if value is not None and value < 0:
                raise ValueError(f"Unsloth: AdEMAMix {name} must not be negative, got {value}.")
        self._maybe_schedule("learning_rate", learning_rate)
        self.betas = tuple(float(beta) for beta in betas)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.t_alpha = t_alpha or None  # 0 is no warmup, as in bitsandbytes
        self.t_beta3 = t_beta3 or None

    def init_single(self, parameter, state):
        state["m1"] = mx.zeros_like(parameter)
        state["m2"] = mx.zeros_like(parameter)
        state["nu"] = mx.zeros_like(parameter)

    def apply_single(self, gradient, parameter, state):
        lr = self.learning_rate.astype(gradient.dtype)
        b1, b2, b3 = self.betas
        # The step is an array under mx.compile, so the warmups use mx ops.
        step = self.step.astype(mx.float32)
        alpha = self.alpha
        if self.t_alpha is not None:
            alpha = mx.minimum(step * alpha / self.t_alpha, alpha)
        c3 = 1 - b3
        if self.t_beta3 is not None and 0.0 < b1 and 0.0 < b3:
            ln1, ln3 = math.log(b1), math.log(b3)
            scale = step / self.t_beta3
            b3 = mx.minimum(mx.exp(ln1 * ln3 / ((1 - scale) * ln3 + scale * ln1)), b3)
            # 1 - b3 before the cast: bfloat16 rounds a b3 near 1 to exactly 1.
            b3, c3 = b3.astype(gradient.dtype), (1 - b3).astype(gradient.dtype)
        if isinstance(alpha, mx.array):
            alpha = alpha.astype(gradient.dtype)
        m1 = b1 * state["m1"] + (1 - b1) * gradient
        m2 = b3 * state["m2"] + c3 * gradient
        nu = b2 * state["nu"] + (1 - b2) * mx.square(gradient)
        state["m1"], state["m2"], state["nu"] = m1, m2, nu
        c1 = (1 / (1 - b1 ** step)).astype(gradient.dtype)
        c2 = mx.rsqrt(1 - b2 ** step).astype(gradient.dtype)
        return parameter - lr * (c1 * m1 + alpha * m2) / (mx.sqrt(nu) * c2 + self.eps)
