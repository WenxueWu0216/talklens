import numpy as np
import pytest
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

from talklens.evaluation.metrics import accuracy
from talklens.experiments.stats import bootstrap_ci, mcnemar, paired_bootstrap


def _paired(b, c, both=50, neither=10):
    a = [True] * both + [True] * b + [False] * c + [False] * neither
    bb = [True] * both + [False] * b + [True] * c + [False] * neither
    return a, bb


def test_mcnemar_chi2_matches_statsmodels():
    a, b = _paired(b=10, c=30)
    ours = mcnemar(a, b)
    ref = sm_mcnemar([[50, 10], [30, 10]], exact=False, correction=True)
    assert (ours["b"], ours["c"]) == (10, 30)
    assert ours["statistic"] == pytest.approx(ref.statistic)
    assert ours["p_value"] == pytest.approx(ref.pvalue)


def test_mcnemar_exact_matches_statsmodels():
    a, b = _paired(b=2, c=9)
    ours = mcnemar(a, b)
    ref = sm_mcnemar([[50, 2], [9, 10]], exact=True)
    assert ours["method"] == "exact binomial"
    assert ours["p_value"] == pytest.approx(ref.pvalue)


def test_mcnemar_no_discordant_pairs():
    a, b = _paired(b=0, c=0)
    assert mcnemar(a, b)["p_value"] == 1.0


def test_bootstrap_ci_covers_mean():
    x = np.random.default_rng(0).normal(5, 1, 400)
    lo, hi, _ = bootstrap_ci(lambda idx: x[idx].mean(), len(x), n_boot=1000, seed=1)
    assert lo < x.mean() < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(400), rel=0.25)


def test_paired_bootstrap_detects_clear_improvement_and_is_reproducible():
    rng = np.random.default_rng(3)
    y = rng.choice(["AGREE", "NONE"], 300)
    pred_a = np.where(rng.random(300) < 0.6, y, "DISAGREE")
    pred_b = np.where(rng.random(300) < 0.9, y, "DISAGREE")
    r1 = paired_bootstrap(y, pred_a, pred_b, accuracy, n_boot=500, seed=7)
    r2 = paired_bootstrap(y, pred_a, pred_b, accuracy, n_boot=500, seed=7)
    assert r1 == r2
    assert r1["diff"] == pytest.approx(accuracy(y, pred_b) - accuracy(y, pred_a))
    assert 0 < r1["ci_low"] < r1["diff"] < r1["ci_high"]
    # Identical systems: zero difference.
    same = paired_bootstrap(y, pred_a, pred_a, accuracy, n_boot=200, seed=1)
    assert same["diff"] == 0 and same["ci_low"] == same["ci_high"] == 0
