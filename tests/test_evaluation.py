import numpy as np
import pytest

from fake_review_detection.evaluation import Prediction, fpr_at_tpr, mcnemar_tests, sample_errors


def prediction(labels):
    labels = np.array(labels)
    return Prediction(labels=labels, p_ai=labels.astype(float))


def test_fpr_at_tpr_is_zero_for_a_perfect_detector():
    assert fpr_at_tpr([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], target_tpr=1.0) == 0


def test_fpr_at_tpr_counts_flagged_humans():
    # Catching both AI reviews means also flagging the human scored 0.7
    assert fpr_at_tpr([0, 0, 1, 1], [0.1, 0.7, 0.6, 0.9], target_tpr=1.0) == 0.5


def test_mcnemar_matches_hand_computed_statistic():
    y = np.ones(40, dtype=int)
    a = prediction([1] * 30 + [0] * 10)   # A alone is right on 30
    b = prediction([0] * 30 + [1] * 10)   # B alone is right on 10
    row = mcnemar_tests(y, {"A": a, "B": b}, pairs=[("A", "B")]).iloc[0]
    assert (row["Only A correct"], row["Only B correct"]) == (30, 10)
    assert row["chi2"] == pytest.approx((30 - 10 - 1) ** 2 / 40)


def test_mcnemar_skips_models_that_were_not_run():
    assert mcnemar_tests(np.array([1]), {"A": prediction([1])}, pairs=[("A", "B")]).empty


def test_sample_errors_returns_only_mistakes():
    errors = sample_errors(["a", "b", "c"], np.array([0, 1, 1]), prediction([1, 1, 0]))
    assert set(errors["text"]) == {"a", "c"}
