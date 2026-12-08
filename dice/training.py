"""Churn-regularized training of the engagement model, Eq. (3).

    Eq. (3)  min over theta of  L(E_c, T_c) + lambda * || grad_theta chi ||^2

L is the binary cross-entropy between predicted engagement E_c and observed
responses T_c. chi is the expected-churn proxy from dice.scoring. The penalty
discourages parameter settings where small changes to the model swing
long-term retention, matching the paper's aim of penalizing campaigns that
yield inconsistent retention signals.

The gradient of the penalty is computed analytically (no autodiff needed):
with E = sigmoid(X theta) and chi = mean(r * (1 - E)),
    g   = grad chi    = -(1/n) X^T [ r * E(1-E) ]
    H   = hess chi    = -(1/n) X^T diag( r * E(1-E)(1-2E) ) X
    grad ||g||^2      = 2 H g
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .scoring import PillarFeatures, PillarWeights, sigmoid


@dataclass
class TrainResult:
    weights: PillarWeights
    loss_history: list = field(default_factory=list)
    penalty_history: list = field(default_factory=list)


def _bce(e: np.ndarray, t: np.ndarray, eps: float = 1e-12) -> float:
    e = np.clip(e, eps, 1 - eps)
    return float(-np.mean(t * np.log(e) + (1 - t) * np.log(1 - e)))


def churn_gradient(x: np.ndarray, e: np.ndarray, churn_risk: np.ndarray) -> np.ndarray:
    """grad_theta chi for chi = mean(r * (1 - E)), E = sigmoid(X theta)."""
    n = x.shape[0]
    return -(x.T @ (churn_risk * e * (1 - e))) / n


def fit(
    x: PillarFeatures,
    responses: np.ndarray,
    churn_risk: np.ndarray,
    lam: float = 1.0,
    lr: float = 0.5,
    epochs: int = 500,
    l2: float = 1e-4,
) -> TrainResult:
    """Fit pillar weights by gradient descent on Eq. (3).

    responses:  observed campaign responses T_c in {0, 1}
    churn_risk: baseline churn risk r_c in [0, 1] per customer
    lam:        lambda, the churn-sensitivity regularization coefficient
    l2:         small ridge term for numerical stability
    """
    X = x.stacked()
    n, d = X.shape
    t = np.asarray(responses, dtype=float)
    r = np.asarray(churn_risk, dtype=float)
    theta = np.zeros(d)
    b = 0.0
    result = TrainResult(weights=PillarWeights.zeros(x.dims))

    for _ in range(epochs):
        e = sigmoid(X @ theta + b)
        # Cross-entropy gradient
        resid = e - t
        g_loss = X.T @ resid / n + l2 * theta
        g_b = float(np.mean(resid))
        # Churn-sensitivity penalty gradient: 2 H g
        g = churn_gradient(X, e, r)
        w = r * e * (1 - e) * (1 - 2 * e)
        h_g = -(X.T @ (w * (X @ g))) / n
        g_pen = 2.0 * h_g
        theta -= lr * (g_loss + lam * g_pen)
        b -= lr * g_b
        result.loss_history.append(_bce(e, t))
        result.penalty_history.append(float(g @ g))

    result.weights = PillarWeights.from_vector(theta, x.dims, intercept=b)
    return result
