r"""Conditional flow matching on the 2-D toy — a regression-type reference objective (E1.10, D26).

Lucid's :class:`lucid.models.generative.flow_matching.FlowMatchingModel` is image-only (a U-Net field), so it
cannot be used here directly. What carries over unchanged is its conditional probability path: the
optimal-transport path of Lipman et al. (2023), :math:`x_t = t\,x_1 + (1 - (1-\sigma_{\min})t)\,x_0` with target
velocity :math:`x_1 - (1-\sigma_{\min})x_0`. :class:`OTPath` delegates step by step to Lucid's
``_path_coefficients`` and is tested bit-for-bit against ``FlowMatchingModel.path_sample`` /
``conditional_target`` (CLAUDE.md §7.2). The velocity field is the same MLP as the drifting generator, fed
:math:`[x_t, t]` in place of :math:`\epsilon`, so the two objectives share the architecture and the condition path.

Sampling integrates :math:`dx/dt = v(x, t, c)` from :math:`t=0` to :math:`1` with a fixed-step Euler solver. The
initial point is the first ``out_dim`` coordinates of the generator noise :math:`\epsilon \sim \mathcal N(0, I)`,
so the evaluation code that feeds :math:`\epsilon` to every arm is shared.
"""

from dataclasses import dataclass, replace
from typing import override

import lucid
import lucid.nn as nn
from lucid import Tensor
from lucid.models.generative.flow_matching._model import _path_coefficients

from affdrift.models.generator import GeneratorSpec, MLPGenerator


@dataclass(frozen=True, slots=True, kw_only=True)
class OTPath:
    """The optimal-transport conditional path, delegated to Lucid (``path='ot'``)."""

    sigma_min: float = 1e-4

    def coefficients(self, t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(a_t, σ_t, a_t', σ_t')`` — Lucid's schedule, unchanged."""
        return _path_coefficients("ot", t, sigma_min=self.sigma_min, beta_min=0.1, beta_max=20.0)

    def path_sample(self, x1: Tensor, x0: Tensor, t: Tensor) -> Tensor:
        """``x_t = a_t x1 + σ_t x0``; ``t`` broadcasts against the sample (trailing singleton dimension)."""
        a, sigma, _, _ = self.coefficients(t)
        return a * x1 + sigma * x0

    def conditional_target(self, x1: Tensor, x0: Tensor, t: Tensor) -> Tensor:
        """``u_t = a_t' x1 + σ_t' x0`` (Lucid's division-free form)."""
        _, _, a_dot, sigma_dot = self.coefficients(t)
        return a_dot * x1 + sigma_dot * x0


class FlowMatchingGenerator(nn.Module):
    """``forward(ε, c)`` returns a sample, like :class:`MLPGenerator`; :meth:`loss` is the training objective."""

    def __init__(self, spec: GeneratorSpec, *, steps: int, sigma_min: float) -> None:
        super().__init__()
        self.field = MLPGenerator(replace(spec, eps_dim=spec.out_dim + 1))   # input [x_t, t] in place of ε
        self.path = OTPath(sigma_min=sigma_min)
        self.out_dim = spec.out_dim
        self.steps = steps

    def velocity(self, x: Tensor, t: Tensor, c: Tensor) -> Tensor:
        """``v(x, t, c)``; ``t`` has the shape of ``x`` without its last dimension, plus a trailing 1."""
        return self.field(lucid.cat([x, t], dim=-1), c)

    def loss(self, x1: Tensor, x0: Tensor, t: Tensor, c: Tensor) -> Tensor:
        """Conditional flow matching: ``E‖v(x_t, t, c) − u_t‖²`` with one data point ``x1`` per row."""
        x_t = self.path.path_sample(x1, x0, t)
        target = self.path.conditional_target(x1, x0, t)
        return ((self.velocity(x_t, t, c) - target) ** 2).mean()

    @override
    def forward(self, eps: Tensor, c: Tensor) -> Tensor:
        """Euler integration of the learned field from ``x_0 = ε[..., :out_dim]``."""
        x = eps[..., : self.out_dim]
        dt = 1.0 / self.steps
        for k in range(self.steps):
            t = lucid.full((*x.shape[:-1], 1), k * dt, device=x.device)
            x = x + dt * self.velocity(x, t, c)
        return x
