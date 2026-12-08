"""DICE (Data-Integrated Campaign Engagement) framework: reference implementation.

Created by Hemant Soni. Licensed under the Apache License 2.0; see LICENSE and NOTICE.
"""

from .operator import dice_operator, relaxation_dynamics, solve_fixed_point
from .scoring import (
    PILLARS,
    PillarFeatures,
    PillarWeights,
    campaign_objective,
    campaign_response_rate,
    engagement_scores,
    expected_churn,
)
from .training import fit
from .valuation import customer_lifetime_value, sam, som, tam

__version__ = "1.0.0"

__all__ = [
    "PILLARS",
    "PillarFeatures",
    "PillarWeights",
    "engagement_scores",
    "campaign_response_rate",
    "expected_churn",
    "campaign_objective",
    "fit",
    "dice_operator",
    "solve_fixed_point",
    "relaxation_dynamics",
    "customer_lifetime_value",
    "tam",
    "sam",
    "som",
]
