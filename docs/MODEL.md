---
title: "DICE Framework Mathematical Model: Equations and DICE Operator"
description: "The equations of the DICE (Data-Integrated Campaign Engagement) framework by Hemant Soni: engagement score, response rate, churn-regularized learning, campaign objective and the DICE Operator, mapped to Python code."
---

# DICE Framework: Mathematical Model

This page sets out the mathematical model of the **DICE (Data-Integrated Campaign Engagement) framework** created by **Hemant Soni**, as published in two peer-reviewed papers, and shows how each equation maps to the reference implementation in [`dice/`](../dice).

Sources:

- **[IEEE]** H. Soni, "Cognitive Campaigns in Telecom: Intelligent Interactions via Data Integrated Campaign Engagement Framework for AI-Driven Customer Experience," *ETCOM 2025*, IEEE. [IEEE Xplore 11436772](https://ieeexplore.ieee.org/document/11436772)
- **[IJARCS]** H. Soni, "The DICE Framework: Data-Integrated Campaign Engagement Architecture for Order-to-Cash Optimization," *International Journal of Advanced Research in Computer Science*, vol. 16, no. 5, 2025. [DOI 10.26483/ijarcs.v16i5.7332](https://doi.org/10.26483/ijarcs.v16i5.7332)

## 1. Four intelligence pillars

Both papers define DICE through four integrated intelligence components:

| Pillar | What it captures | Code |
|---|---|---|
| Customer Intelligence | Demographics, usage, behavior, lifetime value | `PillarFeatures.customer`, weight `alpha` |
| Competitive Intelligence | Competitor offers, pricing and positioning | `PillarFeatures.competitive`, weight `beta` |
| Market Signals | Regulatory, technology and macroeconomic trends | `PillarFeatures.market`, weight `gamma` |
| Augmented Criteria | Psychographics, intent, geography, channel preference | `PillarFeatures.augmented`, weight `kappa` |

## 2. Engagement score

The engagement score of customer $c$ combines the pillars through a link function $f$ (Eq. 1 in [IEEE]):

$$E_c = f\left(\alpha C_c + \beta M_c + \gamma P_c\right)$$

where $C_c$ is the customer intelligence vector, $M_c$ the market intelligence vector (competitor signals and market offers), $P_c$ the psychographic or behavioral profile, and $\alpha, \beta, \gamma$ weights learned in training.

**Implementation.** `engagement_scores()` uses the logistic function for $f$ and gives each of the four pillars its own weight vector, so competitive intelligence and market signals, combined in $M_c$ in [IEEE], are weighted separately:

$$E_c = \sigma\left(\alpha^\top C_c + \beta^\top S_c + \gamma^\top M_c + \kappa^\top A_c + b\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

## 3. Campaign response rate

The campaign response rate is the influence-weighted average of engagement scores across $n$ customers (Eq. 2 in [IEEE]):

$$R = \frac{1}{n} \sum_{c=1}^{n} E_c \times W_c$$

where $W_c$ is the customer influence weight from prior response behavior and segment importance. Code: `campaign_response_rate(e, influence)`.

## 4. Churn-regularized learning

To minimize churn $\chi$, DICE penalizes models whose retention signals are unstable (Eq. 3 in [IEEE]):

$$\min_{\theta} \; L(E_c, T_c) + \lambda \left\lVert \nabla_{\theta} \chi \right\rVert^2$$

where $L$ is the prediction loss between expected and true engagement targets $T_c$, $\lambda$ the churn-sensitivity coefficient, and $\theta$ the model parameters.

**Implementation.** `fit()` uses binary cross-entropy for $L$ and the churn proxy $\chi = \frac{1}{n}\sum_c r_c (1 - E_c)$, the expected churn among customers the campaign does not engage, with $r_c$ the baseline churn risk. The penalty gradient is computed analytically as $2 H g$, with $g = \nabla_\theta \chi$ and $H$ the Hessian of $\chi$; the unit test checks $g$ against finite differences.

## 5. Campaign objective

Engagement gain, operational cost and churn are balanced in one objective (Eq. 4 in [IEEE]):

$$\max_{E_c} \; \left(\eta R - \delta C_{op} - \zeta \chi\right)$$

where $C_{op}$ is the operational expenditure for campaign execution and $\eta, \delta, \zeta$ are proportionality constants. Code: `campaign_objective()`.

## 6. The DICE Operator

[IJARCS] models market interactions as coupled dynamics of the customer state $C$, market conditions $M$, competitive signals $S$ and augmented criteria $A$:

$$\frac{dC}{dt} = f(C, M, S, A)$$

The **DICE Operator** $\mathcal{D}$ maps customer states to engagement states. With step $h$:

$$C_{k+1} = \mathcal{D}(C_k) = C_k + h \, f(C_k, M, S, A)$$

**Convergence condition.** If $\mathcal{D}$ is a contraction, $\lVert \mathcal{D}(x) - \mathcal{D}(y) \rVert \le L \lVert x - y \rVert$ with $L < 1$, the Banach fixed-point theorem gives a unique engagement state $C^{\ast} = \mathcal{D}(C^{\ast})$, reached from any starting state, with error after $k$ steps of at most $\frac{L^k}{1-L} \lVert C_1 - C_0 \rVert$. Code: `dice_operator()` and `solve_fixed_point()`, which also reports an empirical Lipschitz estimate. `relaxation_dynamics()` is an illustrative $f$ that is a contraction whenever $0 < h \cdot \text{rate} < 2$.

## 7. Value and market sizing

Customer lifetime value (from [IJARCS]):

$$CLV = \sum_{t=1}^{T} \frac{R_t - C_t}{(1 + d)^t}$$

with $R_t$ revenue and $C_t$ cost to serve at time $t$, and $d$ the discount rate. Code: `customer_lifetime_value()`.

Market sizing, which DICE extends with propensity, competitive and market-signal factors (from [IJARCS]):

$$TAM = N_{total} \times ARPC, \qquad SAM = N_{target} \times ARPC, \qquad SOM = SAM \times s$$

with $ARPC$ the average annual revenue per customer and $s$ the projected market share. Code: `tam()`, `sam()`, `som()`.

## Scope of this implementation

This is a reference implementation of the published equations for study, teaching and extension. It is not the production system described in the papers, and the example in [`examples/quickstart.py`](../examples/quickstart.py) runs on synthetic data only.
