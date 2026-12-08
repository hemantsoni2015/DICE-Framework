"""DICE quickstart on SYNTHETIC data.

All numbers below are randomly generated for demonstration only. They are not
results from any operator or study and say nothing about real-world performance.

Run from the repository root:
    python examples/quickstart.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dice  # noqa: E402

rng = np.random.default_rng(7)
n = 5_000

# Synthetic pillar features (standardized), one row per customer
x = dice.PillarFeatures(
    customer=rng.normal(size=(n, 3)),     # e.g. tenure, usage, lifetime value
    competitive=rng.normal(size=(n, 2)),  # e.g. competitor offer pressure, price gap
    market=rng.normal(size=(n, 2)),       # e.g. 5G demand signal, regulatory event
    augmented=rng.normal(size=(n, 2)),    # e.g. intent signal, channel preference fit
)

# Synthetic ground truth used only to generate example responses
true_theta = np.array([0.8, 0.4, 0.6, -0.5, -0.3, 0.3, 0.2, 0.9, 0.5])
p = dice.scoring.sigmoid(x.stacked() @ true_theta - 1.5)
responses = rng.binomial(1, p)
churn_risk = rng.uniform(0.02, 0.30, size=n)

# Eq. (3): churn-regularized fit
result = dice.fit(x, responses, churn_risk, lam=1.0, epochs=400)
e = dice.engagement_scores(x, result.weights)  # Eq. (1)

R = dice.campaign_response_rate(e)            # Eq. (2)
chi = dice.expected_churn(e, churn_risk)
J = dice.campaign_objective(R, operational_cost=0.05, churn=chi, eta=1.0, delta=1.0, zeta=2.0)  # Eq. (4)

print(f"Training loss: {result.loss_history[0]:.4f} -> {result.loss_history[-1]:.4f}")
print(f"Expected response rate R: {R:.4f}")
print(f"Expected churn proxy chi: {chi:.4f}")
print(f"Campaign objective J:     {J:.4f}")

# Target the top 10% of customers by engagement score
top = np.argsort(-e)[: n // 10]
print(f"Mean engagement, top decile vs all: {e[top].mean():.3f} vs {e.mean():.3f}")

# DICE Operator: state relaxes toward a target engagement profile
D = dice.dice_operator(dice.relaxation_dynamics(target=[0.7, 0.4, 0.9], rate=1.0), step=0.5)
fp = dice.solve_fixed_point(D, c0=np.zeros(3))
print(f"Fixed point {np.round(fp.state, 4)} in {fp.iterations} steps, "
      f"Lipschitz estimate {fp.lipschitz_estimate:.2f} (<1 means contraction)")

# Customer lifetime value over 3 periods at a 10% discount rate (illustrative inputs)
print(f"CLV example: {dice.customer_lifetime_value([100, 100, 100], [40, 40, 40], 0.10):.2f}")
