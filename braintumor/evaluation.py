"""Evaluation of the hierarchical model and of the flat 3-class baseline."""

import os
import time
from typing import Dict, Optional

import numpy as np

from . import CLASS_NAMES, PITUITARY
from .data import read_index
from .dataset import PRIMARY, SECONDARY, as_model_input, load_images
from .metrics import evaluate_predictions, format_report, plot_confusion_matrix, plot_roc
from .training import get_split, run_dir_for
from .utils import save_json


def _test_set(edges_root: str, run_dir: str, seed: int, size: int,
              index_path: Optional[str] = None):
    samples = read_index(index_path or os.path.join(edges_root, "index.csv"))
    _, test_idx = get_split(samples, run_dir, seed)
    test = [samples[i] for i in test_idx]
    x = load_images(test, edges_root, size)
    y = np.array([s.label for s in test])
    return test, x, y


def _save(result: Dict, out_dir: str, y, prob, title: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    save_json(result, os.path.join(out_dir, "metrics.json"))
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write(format_report(result) + "\n")
    plot_confusion_matrix(result["confusion_matrix"], result["confusion_labels"],
                          os.path.join(out_dir, "confusion_matrix.png"), title)
    if prob is not None:
        plot_roc(y, prob, os.path.join(out_dir, "roc_curve.png"))


def evaluate_hierarchical(edges_root: str, output_dir: str, seed: int,
                          input_size: int = 256, batch_size: int = 32,
                          index_path: Optional[str] = None) -> Dict:
    from .hierarchical import HierarchicalClassifier

    run_dir = run_dir_for(output_dir, seed)
    test, x, y = _test_set(edges_root, run_dir, seed, input_size, index_path)
    clf = HierarchicalClassifier.from_files(
        os.path.join(run_dir, "primary", "model.keras"),
        os.path.join(run_dir, "secondary", "model.keras"))

    clf.predict(x[:min(len(x), batch_size)], batch_size)  # warm-up
    start = time.perf_counter()
    pred = clf.predict(x, batch_size)
    seconds = time.perf_counter() - start
    prob = clf.predict_proba(x, batch_size)

    result = evaluate_predictions(y, pred, prob)
    result["seconds_per_image"] = seconds / len(x)
    result["seed"] = seed

    # Accuracy of each stage on its own sub-problem
    p1 = clf.primary.predict(as_model_input(x), batch_size=batch_size, verbose=0)
    y1 = (y == PITUITARY).astype(int)
    result["primary_accuracy"] = float((p1.argmax(1) == y1).mean())
    keep, y2 = SECONDARY.select(y)
    if len(keep):
        p2 = clf.secondary.predict(as_model_input(x[keep]), batch_size=batch_size, verbose=0)
        result["secondary_accuracy"] = float((p2.argmax(1) == y2).mean())

    out_dir = os.path.join(run_dir, "eval_hierarchical")
    _save(result, out_dir, y, prob, f"Hierarchical model - seed {seed}")
    save_json({"id": [s.id for s in test], "label": y, "pred": pred, "prob": prob},
              os.path.join(out_dir, "predictions.json"))
    return result


def evaluate_single(edges_root: str, output_dir: str, seed: int,
                    input_size: int = 256, batch_size: int = 32,
                    index_path: Optional[str] = None) -> Dict:
    from .models import load_classifier

    run_dir = run_dir_for(output_dir, seed)
    test, x, y = _test_set(edges_root, run_dir, seed, input_size, index_path)
    model = load_classifier(os.path.join(run_dir, "single", "model.keras"))
    start = time.perf_counter()
    prob = model.predict(as_model_input(x), batch_size=batch_size, verbose=0)
    seconds = time.perf_counter() - start
    pred = prob.argmax(1)  # SINGLE task order == CLASS_NAMES order
    result = evaluate_predictions(y, pred, prob)
    result["seconds_per_image"] = seconds / len(x)
    result["seed"] = seed
    out_dir = os.path.join(run_dir, "eval_single")
    _save(result, out_dir, y, prob, f"Single 3-class classifier - seed {seed}")
    return result


def summarize(results, path_csv: str) -> str:
    """Table 3: correct counts per class and accuracy for every experiment."""
    order = ("glioma", "meningioma", "pituitary")
    rows = ["experiment,seed," + ",".join(order) + ",accuracy"]
    text = [f"{'Exp':<5}{'Seed':<6}" + "".join(f"{c.capitalize():>12}" for c in order)
            + f"{'Accuracy (%)':>15}"]
    for k, r in enumerate(results, 1):
        rows.append(f"{k},{r['seed']}," + ",".join(str(r['correct'][c]) for c in order)
                    + f",{r['accuracy'] * 100:.2f}")
        text.append(f"{k:<5}{r['seed']:<6}" + "".join(f"{r['correct'][c]:>12d}" for c in order)
                    + f"{r['accuracy'] * 100:>15.2f}")
    class_acc = {c: np.mean([r["class_accuracy"][c] for r in results]) * 100 for c in order}
    mean_acc = np.mean([r["accuracy"] for r in results]) * 100
    rows.append("average,," + ",".join(f"{class_acc[c]:.2f}" for c in order) + f",{mean_acc:.2f}")
    text.append(f"{'Avg (%)':<11}" + "".join(f"{class_acc[c]:>12.2f}" for c in order)
                + f"{mean_acc:>15.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(path_csv)), exist_ok=True)
    with open(path_csv, "w") as f:
        f.write("\n".join(rows) + "\n")
    return "\n".join(text)


__all__ = ["evaluate_hierarchical", "evaluate_single", "summarize", "CLASS_NAMES"]
