"""Metrics, McNemar significance tests, and error analysis."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from statsmodels.stats.contingency_tables import mcnemar

MCNEMAR_PAIRS = (
    ("Enhanced LR", "Random Forest"),
    ("Enhanced LR", "RoBERTa"),
    ("RoBERTa", "Robust RoBERTa"),
)


@dataclass
class Prediction:
    labels: np.ndarray  # 0 = human, 1 = AI
    p_ai: np.ndarray    # predicted probability of being AI-generated


def fpr_at_tpr(y_true, p_ai, target_tpr=0.95):
    """False-positive rate at the ROC point closest to the target recall."""
    fpr, tpr, _ = roc_curve(y_true, p_ai)
    return float(fpr[np.argmin(np.abs(tpr - target_tpr))])


def summarize(y_true, predictions, cv_scores):
    """Build the results table, one row per detector."""
    rows = []
    for name, pred in predictions.items():
        cv = cv_scores.get(name)  # transformers are too expensive to cross-validate
        rows.append({
            "Model": name,
            "CV F1 (mean±std)": f"{cv[0]:.4f} ± {cv[1]:.4f}" if cv else "—",
            "Test Acc": accuracy_score(y_true, pred.labels),
            "Test F1": f1_score(y_true, pred.labels, average="macro"),
            "Test AUC": roc_auc_score(y_true, pred.p_ai),
            "FPR@95%TPR": fpr_at_tpr(y_true, pred.p_ai),
        })
    return pd.DataFrame(rows)


def mcnemar_tests(y_true, predictions, pairs=MCNEMAR_PAIRS):
    """Paired significance tests for every pair whose models were both run."""
    rows = []
    for a, b in pairs:
        if a not in predictions or b not in predictions:
            continue
        a_correct = predictions[a].labels == y_true
        b_correct = predictions[b].labels == y_true
        only_a = int(np.sum(a_correct & ~b_correct))
        only_b = int(np.sum(~a_correct & b_correct))
        test = mcnemar([[0, only_a], [only_b, 0]], exact=False, correction=True)
        rows.append({
            "Model A": a, "Model B": b,
            "Only A correct": only_a, "Only B correct": only_b,
            "chi2": test.statistic, "p-value": test.pvalue,
        })
    return pd.DataFrame(rows)


def sample_errors(texts, y_true, prediction, n=50, seed=42):
    """Sample misclassified reviews for manual inspection."""
    names = {0: "OR (human)", 1: "CG (AI)"}
    wrong = np.flatnonzero(prediction.labels != y_true)
    picked = np.random.RandomState(seed).choice(wrong, min(n, len(wrong)), replace=False)
    return pd.DataFrame([{
        "true_label": names[y_true[i]],
        "predicted": names[prediction.labels[i]],
        "p_ai": round(float(prediction.p_ai[i]), 4),
        "text": str(texts[i])[:300],
    } for i in picked])
