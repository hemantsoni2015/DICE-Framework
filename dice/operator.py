"""The DICE Operator: customer-state dynamics and fixed-point iteration.

Following H. Soni, "The DICE Framework: Data-Integrated Campaign Engagement
Architecture for Order-to-Cash Optimization," IJARCS 16(5), 2025
(DOI 10.26483/ijarcs.v16i5.7332), market interactions are modeled as

    dC/dt = f(C, M, S, A)

with C the customer state, M market conditions, S competitive signals and
A augmented criteria. The DICE Operator D maps a customer state to the next
engagement state. Discretizing with step h gives

    C_{k+1} = D(C_k) = C_k + h * f(C_k, M, S, A)

Convergence condition used here: if D is a contraction, i.e. Lipschitz with
constant L < 1 (||D(x) - D(y)|| <= L ||x - y||), the Banach fixed-point theorem
guarantees a unique engagement state C* = D(C*) and convergence from any start,
with error after k steps at most L^k / (1 - L) * ||C_1 - C_0||.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class FixedPointResult:
    state: np.ndarray
    iterations: int
    converged: bool
    lipschitz_estimate: float
    residuals: list


def dice_operator(
    f: Callable[[np.ndarray], np.ndarray], step: float = 0.1
) -> Callable[[np.ndarray], np.ndarray]:
    """Build D(C) = C + h * f(C) from a state derivative f (M, S, A closed over)."""

    def D(c: np.ndarray) -> np.ndarray:
        return c + step * f(c)

    return D


def solve_fixed_point(
    D: Callable[[np.ndarray], np.ndarray],
    c0: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 10_000,
) -> FixedPointResult:
    """Iterate C_{k+1} = D(C_k) to the DICE engagement state C*.

    Reports an empirical Lipschitz estimate max ||D(C_k) - D(C_{k-1})|| /
    ||C_k - C_{k-1}||; values below 1 indicate a contraction along the path.
    """
    c_prev = np.asarray(c0, dtype=float)
    c = D(c_prev)
    residuals, ratios = [float(np.linalg.norm(c - c_prev))], []
    for k in range(1, max_iter + 1):
        c_next = D(c)
        step_now = float(np.linalg.norm(c_next - c))
        if residuals[-1] > 0:
            ratios.append(step_now / residuals[-1])
        residuals.append(step_now)
        c_prev, c = c, c_next
        if step_now < tol:
            return FixedPointResult(c, k, True, max(ratios, default=0.0), residuals)
    return FixedPointResult(c, max_iter, False, max(ratios, default=float("nan")), residuals)


def relaxation_dynamics(
    target: np.ndarray, rate: float = 1.0
) -> Callable[[np.ndarray], np.ndarray]:
    """Illustrative f: the state relaxes toward a target engagement profile
    g(M, S, A) at a given rate, f(C) = -rate * (C - target). With step h,
    D is a contraction whenever 0 < h * rate < 2 (L = |1 - h * rate|)."""
    target = np.asarray(target, dtype=float)

    def f(c: np.ndarray) -> np.ndarray:
        return -rate * (c - target)

    return f
