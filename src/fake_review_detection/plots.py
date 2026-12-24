"""Figures for the results table, ROC curves, and confusion matrices."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

BLUE, GRAY = "#2563eb", "#94a3b8"


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_comparison(summary, path):
    """Accuracy next to FPR@95%TPR, both sorted by accuracy."""
    table = summary.sort_values("Test Acc")
    panels = (
        ("Test Acc", "Test accuracy (higher is better)", "max"),
        ("FPR@95%TPR", "Honest reviews flagged at 95% recall (lower is better)", "min"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.55 * len(table) + 1.4), sharey=True)
    for ax, (column, title, best) in zip(axes, panels):
        values = table[column].to_numpy() * 100
        winner = getattr(values, best)()
        bars = ax.barh(table["Model"], values, height=0.65,
                       color=[BLUE if v == winner else GRAY for v in values])
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=11)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_xlim(0, 112)
        ax.xaxis.set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=11)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    fig.tight_layout(w_pad=3)
    _save(fig, path)


def plot_roc(y_true, predictions, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    for name, pred in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, pred.p_ai)
        ax.plot(fpr, tpr, linewidth=2.5, label=f"{name} (AUC={roc_auc_score(y_true, pred.p_ai):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curves")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    _save(fig, path)


def plot_confusion_matrices(y_true, predictions, path):
    columns = 2 if len(predictions) <= 4 else 3
    rows = int(np.ceil(len(predictions) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.2 * rows), squeeze=False)
    for ax in axes.flat[len(predictions):]:
        ax.axis("off")
    for ax, (name, pred) in zip(axes.flat, predictions.items()):
        sns.heatmap(confusion_matrix(y_true, pred.labels), annot=True, fmt="d", cmap="Blues",
                    cbar=False, ax=ax, xticklabels=["Human", "AI"], yticklabels=["Human", "AI"])
        ax.set(xlabel="Predicted", ylabel="Actual", title=name)
    fig.tight_layout()
    _save(fig, path)
