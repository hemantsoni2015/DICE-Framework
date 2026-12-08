import numpy as np
import pytest

import dice
from dice.training import churn_gradient


def _features(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return dice.PillarFeatures(
        customer=rng.normal(size=(n, 2)),
        competitive=rng.normal(size=(n, 1)),
        market=rng.normal(size=(n, 1)),
        augmented=rng.normal(size=(n, 1)),
    )


def test_engagement_scores_in_unit_interval():
    x = _features()
    w = dice.PillarWeights.from_vector(np.ones(5), x.dims)
    e = dice.engagement_scores(x, w)
    assert e.shape == (200,)
    assert np.all((e > 0) & (e < 1))


def test_zero_weights_give_half():
    x = _features()
    e = dice.engagement_scores(x, dice.PillarWeights.zeros(x.dims))
    assert np.allclose(e, 0.5)


def test_response_rate_eq2():
    e = np.array([0.2, 0.4, 0.6])
    w = np.array([1.0, 2.0, 0.5])
    assert dice.campaign_response_rate(e, w) == pytest.approx((0.2 + 0.8 + 0.3) / 3)
    assert dice.campaign_response_rate(e) == pytest.approx(0.4)


def test_objective_eq4():
    assert dice.campaign_objective(0.5, 0.1, 0.2, eta=2, delta=1, zeta=3) == pytest.approx(0.3)


def test_mismatched_rows_rejected():
    with pytest.raises(ValueError):
        dice.PillarFeatures(np.zeros((3, 1)), np.zeros((2, 1)), np.zeros((3, 1)), np.zeros((3, 1)))


def test_churn_gradient_matches_finite_difference():
    x = _features(50, seed=1)
    X = x.stacked()
    rng = np.random.default_rng(2)
    theta = rng.normal(size=X.shape[1]) * 0.3
    r = rng.uniform(0, 0.3, size=50)

    def chi(th):
        return dice.expected_churn(dice.scoring.sigmoid(X @ th), r)

    g = churn_gradient(X, dice.scoring.sigmoid(X @ theta), r)
    eps = 1e-6
    num = np.array([(chi(theta + eps * np.eye(len(theta))[i]) - chi(theta - eps * np.eye(len(theta))[i])) / (2 * eps)
                    for i in range(len(theta))])
    assert np.allclose(g, num, atol=1e-7)


def test_fit_reduces_loss():
    x = _features(1000, seed=3)
    rng = np.random.default_rng(4)
    p = dice.scoring.sigmoid(x.stacked() @ np.array([1.0, -0.5, 0.7, 0.3, 0.8]))
    t = rng.binomial(1, p)
    res = dice.fit(x, t, rng.uniform(0, 0.3, 1000), lam=1.0, epochs=200)
    assert res.loss_history[-1] < res.loss_history[0]


def test_fixed_point_contraction():
    target = np.array([0.7, 0.2])
    D = dice.dice_operator(dice.relaxation_dynamics(target, rate=1.0), step=0.5)
    res = dice.solve_fixed_point(D, np.zeros(2))
    assert res.converged
    assert np.allclose(res.state, target, atol=1e-6)
    assert res.lipschitz_estimate == pytest.approx(0.5, abs=1e-6)


def test_clv_known_value():
    # (60/1.1) + (60/1.21) + (60/1.331)
    assert dice.customer_lifetime_value([100] * 3, [40] * 3, 0.10) == pytest.approx(149.211119, rel=1e-6)


def test_market_sizing():
    s = dice.sam(1000, 50.0)
    assert dice.tam(5000, 50.0) == 250000.0
    assert dice.som(s, 0.1) == pytest.approx(5000.0)
    with pytest.raises(ValueError):
        dice.som(s, 1.5)
