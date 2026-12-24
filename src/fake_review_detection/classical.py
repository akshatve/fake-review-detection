"""Classical detectors: tuning, cross-validation, and final fits."""

from dataclasses import dataclass
from itertools import product
from typing import Callable

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB

from .data import SEED
from .evaluation import Prediction
from .features import FeatureBuilder


def _logistic_regression(C):
    return LogisticRegression(max_iter=1000, C=C, random_state=SEED)


def _naive_bayes(alpha):
    return MultinomialNB(alpha=alpha)


def _random_forest(n_estimators, max_depth):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=SEED, n_jobs=-1
    )


@dataclass(frozen=True)
class Detector:
    build: Callable
    grid: dict
    stylometric: bool = False


_LR_GRID = {"C": (0.1, 0.5, 1.0, 2.0, 4.0)}

DETECTORS = {
    "Logistic Regression": Detector(_logistic_regression, _LR_GRID),
    "Naive Bayes": Detector(_naive_bayes, {"alpha": (0.01, 0.05, 0.1, 0.3, 1.0)}),
    "Random Forest": Detector(
        _random_forest, {"n_estimators": (100, 200), "max_depth": (20, 40, None)}
    ),
    "Enhanced LR": Detector(_logistic_regression, _LR_GRID, stylometric=True),
}


def tune(detector, X_train, y_train, X_val, y_val):
    """Grid search on validation macro F1. Return (best_params, best_score)."""
    best_params, best_score = None, -1.0
    for values in product(*detector.grid.values()):
        params = dict(zip(detector.grid, values))
        model = detector.build(**params).fit(X_train, y_train)
        score = f1_score(y_val, model.predict(X_val), average="macro")
        if score > best_score:
            best_params, best_score = params, score
    return best_params, best_score


def run_classical(split):
    """Tune on validation, refit on train+val, and predict the test set.

    Returns (predictions, cv_scores), both keyed by detector name.
    """
    features = FeatureBuilder().fit(split.X_train)
    # Each entry is a (tfidf, tfidf + stylometric) pair
    train, val, trainval, test = (
        features.transform(X)
        for X in (split.X_train, split.X_val, split.X_trainval, split.X_test)
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    predictions, cv_scores = {}, {}
    for name, detector in DETECTORS.items():
        i = int(detector.stylometric)
        params, val_f1 = tune(detector, train[i], split.y_train, val[i], split.y_val)
        scores = cross_val_score(
            detector.build(**params), trainval[i], split.y_trainval,
            cv=folds, scoring="f1_macro", n_jobs=-1,
        )
        cv_scores[name] = (scores.mean(), scores.std())
        print(f"  {name}: {params}, val F1 {val_f1:.4f}, "
              f"CV F1 {scores.mean():.4f} ± {scores.std():.4f}")

        model = detector.build(**params).fit(trainval[i], split.y_trainval)
        predictions[name] = Prediction(
            labels=model.predict(test[i]), p_ai=model.predict_proba(test[i])[:, 1]
        )
    return predictions, cv_scores
