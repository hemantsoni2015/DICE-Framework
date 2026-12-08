"""Value calculations used by the DICE framework.

From H. Soni, IJARCS 16(5), 2025 (DOI 10.26483/ijarcs.v16i5.7332):

    CLV = sum_{t=1..T} (R_t - C_t) / (1 + d)^t
    TAM = total potential customers x average annual revenue per customer
    SAM = target-market potential customers x average annual revenue per customer
    SOM = SAM x projected market share
"""

from __future__ import annotations

import numpy as np


def customer_lifetime_value(revenue, cost, discount_rate: float) -> float:
    """CLV of one customer from per-period revenue R_t and cost C_t, t = 1..T."""
    r = np.asarray(revenue, dtype=float)
    c = np.asarray(cost, dtype=float)
    if r.shape != c.shape:
        raise ValueError("revenue and cost must have the same length.")
    t = np.arange(1, r.size + 1)
    return float(np.sum((r - c) / (1.0 + discount_rate) ** t))


def tam(total_potential_customers: float, arpc: float) -> float:
    """Total Addressable Market."""
    return total_potential_customers * arpc


def sam(target_market_customers: float, arpc: float) -> float:
    """Serviceable Addressable Market."""
    return target_market_customers * arpc


def som(sam_value: float, projected_market_share: float) -> float:
    """Serviceable Obtainable Market."""
    if not 0.0 <= projected_market_share <= 1.0:
        raise ValueError("projected_market_share must be between 0 and 1.")
    return sam_value * projected_market_share
