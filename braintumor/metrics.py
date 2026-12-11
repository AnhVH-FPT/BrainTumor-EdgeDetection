"""Evaluation metrics and figures (Section 4.2, Tables 3-4, Figs. 7-8)."""

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, roc_curve)

from . import CLASS_NAMES, DISPLAY_ORDER


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                         y_prob: np.ndarray = None) -> Dict:
    """Accuracy, per-class correct counts, precision / recall / F1, AUC."""
    labels = list(DISPLAY_ORDER)
    names = [CLASS_NAMES[i] for i in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_test": int(len(y_true)),
        "support": {n: int(cm[i].sum()) for i, n in enumerate(names)},
        # Table 3 lists the number of correctly classified slices per class
        "correct": {n: int(cm[i, i]) for i, n in enumerate(names)},
        "class_accuracy": {n: float(cm[i, i] / max(cm[i].sum(), 1))
                           for i, n in enumerate(names)},
        "confusion_matrix": cm.tolist(),
        "confusion_labels": names,
        "report": report,
    }
    if y_prob is not None:
        result["auc"] = {}
        for c in labels:
            if len(np.unique(y_true == c)) == 2:
                fpr, tpr, _ = roc_curve(y_true == c, y_prob[:, c])
                result["auc"][CLASS_NAMES[c]] = float(auc(fpr, tpr))
    return result


def format_report(result: Dict) -> str:
    """Text version of Table 4."""
    rep = result["report"]
    lines = [f"{'Class':<14}{'Precision':>10}{'Recall':>10}{'F1-score':>10}{'Support':>10}"]
    for name in result["confusion_labels"]:
        r = rep[name]
        lines.append(f"{name.capitalize():<14}{r['precision']:>10.2f}{r['recall']:>10.2f}"
                     f"{r['f1-score']:>10.2f}{int(r['support']):>10d}")
    lines.append(f"{'Accuracy':<14}{result['accuracy'] * 100:>29.2f}%")
    for key, label in (("macro avg", "Macro Avg"), ("weighted avg", "Weighted Avg")):
        r = rep[key]
        lines.append(f"{label:<14}{r['precision']:>10.2f}{r['recall']:>10.2f}"
                     f"{r['f1-score']:>10.2f}{int(r['support']):>10d}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm: Sequence[Sequence[int]], labels: Sequence[str],
                          path: str, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, path: str,
             title: str = "Receiver Operating Characteristic for Multiple Classes") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    for c in DISPLAY_ORDER:
        if len(np.unique(y_true == c)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true == c, y_prob[:, c])
        ax.plot(fpr, tpr, lw=1.5,
                label=f"ROC curve of {CLASS_NAMES[c]} (area = {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
