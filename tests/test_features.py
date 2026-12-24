import numpy as np

from fake_review_detection.features import STYLOMETRIC_FEATURES, stylometric_features


def features_of(text):
    return dict(zip(STYLOMETRIC_FEATURES, stylometric_features([text])[0]))


def test_counts_and_ratios():
    f = features_of("I love it! Do you love it? Yes 10")
    assert f["word_count"] == 9
    assert f["sentence_count"] == 3
    assert f["exclamation_count"] == 1
    assert f["question_count"] == 1
    assert f["type_token_ratio"] == 7 / 9
    assert f["digit_ratio"] == 2 / 33


def test_empty_text_gives_finite_features():
    values = stylometric_features(["", "!!!"])
    assert values.shape == (2, 15)
    assert np.isfinite(values).all()
