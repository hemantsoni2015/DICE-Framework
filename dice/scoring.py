"""Engagement scoring and campaign objective for the DICE framework.

Equations follow H. Soni, "Cognitive Campaigns in Telecom: Intelligent
Interactions via Data Integrated Campaign Engagement Framework for AI-Driven
Customer Experience," ETCOM 2025, IEEE (IEEE Xplore document 11436772):

    Eq. (1)  E_c = f(alpha * C_c + beta * M_c + gamma * P_c)
    Eq. (2)  R   = (1/n) * sum_c E_c * W_c
    Eq. (4)  max over E_c of (eta * R - delta * C_op - zeta * chi)

This reference implementation uses the four DICE intelligence pillars named in
both DICE papers (Customer Intelligence, Competitive Intelligence, Market
Signals, Augmented Criteria). Eq. (1) is therefore written with one weight
vector per pillar, and f is the logistic function, so E_c lies in (0, 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PILLARS = ("customer", "competitive", "market", "augmented")


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function, the link f in Eq. (1)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass
class PillarFeatures:
    """Feature matrices for the four DICE pillars, one row per customer.

    customer:    Customer Intelligence (demographics, usage, lifetime value)
    competitive: Competitive Intelligence (competitor offers, pricing position)
    market:      Market Signals (regulatory, technology and demand trends)
    augmented:   Augmented Criteria (psychographics, intent, channel preference)
    """

    customer: np.ndarray
    competitive: np.ndarray
    market: np.ndarray
    augmented: np.ndarray

    def __post_init__(self) -> None:
        mats = [np.atleast_2d(np.asarray(getattr(self, p), dtype=float)) for p in PILLARS]
        n = {m.shape[0] for m in mats}
        if len(n) != 1:
            raise ValueError("All pillars must have the same number of customers (rows).")
        for p, m in zip(PILLARS, mats):
            setattr(self, p, m)

    @property
    def n_customers(self) -> int:
        return self.customer.shape[0]

    @property
    def dims(self) -> dict:
        return {p: getattr(self, p).shape[1] for p in PILLARS}

    def stacked(self) -> np.ndarray:
        """Concatenate pillars into one design matrix X (n x d)."""
        return np.hstack([getattr(self, p) for p in PILLARS])


@dataclass
class PillarWeights:
    """Weight vectors per pillar: alpha (customer), beta (competitive),
    gamma (market), kappa (augmented), plus an intercept."""

    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    kappa: np.ndarray
    intercept: float = 0.0

    @classmethod
    def zeros(cls, dims: dict) -> "PillarWeights":
        return cls(*(np.zeros(dims[p]) for p in PILLARS))

    def vector(self) -> np.ndarray:
        return np.concatenate([self.alpha, self.beta, self.gamma, self.kappa])

    @classmethod
    def from_vector(cls, theta: np.ndarray, dims: dict, intercept: float = 0.0) -> "PillarWeights":
        parts, i = [], 0
        for p in PILLARS:
            parts.append(np.asarray(theta[i : i + dims[p]], dtype=float))
            i += dims[p]
        return cls(*parts, intercept=intercept)


def engagement_scores(x: PillarFeatures, w: PillarWeights) -> np.ndarray:
    """Eq. (1): E_c = f(alpha.C_c + beta.S_c + gamma.M_c + kappa.A_c + b)."""
    z = (
        x.customer @ w.alpha
        + x.competitive @ w.beta
        + x.market @ w.gamma
        + x.augmented @ w.kappa
        + w.intercept
    )
    return sigmoid(z)


def campaign_response_rate(e: np.ndarray, influence: np.ndarray | None = None) -> float:
    """Eq. (2): R = (1/n) * sum_c E_c * W_c.

    influence holds the customer influence weights W_c (from prior response
    behavior and segment importance). Defaults to 1 for every customer.
    """
    e = np.asarray(e, dtype=float)
    wc = np.ones_like(e) if influence is None else np.asarray(influence, dtype=float)
    if wc.shape != e.shape:
        raise ValueError("influence must have one weight per customer.")
    return float(np.mean(e * wc))


def expected_churn(e: np.ndarray, churn_risk: np.ndarray) -> float:
    """Churn proxy chi: expected churn among customers the campaign does not
    engage, chi = (1/n) * sum_c r_c * (1 - E_c), where r_c is baseline churn risk."""
    e = np.asarray(e, dtype=float)
    r = np.asarray(churn_risk, dtype=float)
    return float(np.mean(r * (1.0 - e)))


def campaign_objective(
    response_rate: float,
    operational_cost: float,
    churn: float,
    eta: float = 1.0,
    delta: float = 1.0,
    zeta: float = 1.0,
) -> float:
    """Eq. (4): J = eta * R - delta * C_op - zeta * chi.

    eta, delta and zeta are proportionality constants that put engagement
    gain, operational cost and churn penalty on a common scale.
    """
    return eta * response_rate - delta * operational_cost - zeta * churn
