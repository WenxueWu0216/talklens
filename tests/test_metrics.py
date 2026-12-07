import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

from talklens.config import LABELS
from talklens.evaluation import metrics, routing

Y_TRUE = ["AGREE", "AGREE", "DISAGREE", "NONE", "NONE", "DECISION", "NONE", "AGREE", "DISAGREE", "NONE"]
Y_PRED = ["AGREE", "NONE", "DISAGREE", "NONE", "AGREE", "NONE", "NONE", "AGREE", "AGREE", "DECISION"]


def test_confusion_matches_sklearn():
    cm = metrics.confusion(Y_TRUE, Y_PRED)
    np.testing.assert_array_equal(cm.to_numpy(), confusion_matrix(Y_TRUE, Y_PRED, labels=LABELS))
    assert cm.loc["AGREE", "NONE"] == 1


def test_per_label_matches_sklearn():
    ours = metrics.per_label(Y_TRUE, Y_PRED).set_index("label")
    p, r, f, s = precision_recall_fscore_support(Y_TRUE, Y_PRED, labels=LABELS, zero_division=0)
    np.testing.assert_allclose(ours.loc[LABELS, "precision"], p)
    np.testing.assert_allclose(ours.loc[LABELS, "recall"], r)
    np.testing.assert_allclose(ours.loc[LABELS, "f1"], f)
    np.testing.assert_array_equal(ours.loc[LABELS, "support"], s)
    # Hand check: AGREE precision = 2 / 4 predicted, recall = 2 / 3.
    assert ours.loc["AGREE", "precision"] == pytest.approx(0.5)
    assert ours.loc["AGREE", "recall"] == pytest.approx(2 / 3)


def test_kappa_matches_sklearn_with_and_without_weights():
    assert metrics.cohen_kappa(Y_TRUE, Y_PRED) == pytest.approx(cohen_kappa_score(Y_TRUE, Y_PRED))
    w = np.arange(1, 11, dtype=float)
    assert metrics.cohen_kappa(Y_TRUE, Y_PRED, sample_weight=w) == pytest.approx(
        cohen_kappa_score(Y_TRUE, Y_PRED, sample_weight=w))
    assert metrics.cohen_kappa(Y_TRUE, Y_TRUE) == pytest.approx(1.0)


def test_weighted_metrics_reweight_strata():
    # Up-weighting NONE rows changes accuracy in the expected direction.
    y_true = ["NONE", "NONE", "AGREE", "AGREE"]
    y_pred = ["NONE", "NONE", "NONE", "AGREE"]
    assert metrics.accuracy(y_true, y_pred) == 0.75
    assert metrics.accuracy(y_true, y_pred, sample_weight=[10, 10, 1, 1]) == pytest.approx(21 / 22)


def test_coverage_accuracy_curve_and_operating_point():
    conf = [0.9, 0.8, 0.8, 0.6, 0.3]
    correct = [True, True, False, True, False]
    curve = routing.coverage_accuracy_curve(conf, correct)
    assert list(curve.coverage) == [1.0, 0.8, 0.6, 0.2]
    assert curve.iloc[0].accuracy == pytest.approx(3 / 5)
    assert curve.iloc[2].accuracy == pytest.approx(2 / 3)  # ties at 0.8 kept together
    assert curve.iloc[-1].accuracy == 1.0
    op = routing.operating_point(curve, 0.75)
    assert op["threshold"] == 0.6 and op["coverage"] == 0.8
    assert routing.operating_point(curve, 1.01) is None
    assert list(routing.route(conf, 0.8)) == ["auto", "auto", "auto", "human_review", "human_review"]


def test_calibration_ece():
    table, ece = routing.calibration_table([0.95, 0.95, 0.55, 0.55], [True, True, True, False], n_bins=10)
    assert ece == pytest.approx(0.5 * 0.05 + 0.5 * 0.05)
    assert table.n.sum() == 4
