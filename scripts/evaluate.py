"""Evaluate trained models on the 30 % test split of each experiment.

    python scripts/evaluate.py --mode hierarchical --seeds 1 2 3 4 5
    python scripts/evaluate.py --mode single       --seeds 1

For every seed, metrics.json, classification_report.txt, confusion_matrix.png
and roc_curve.png are written to ``<output>/seed_<k>/eval_<mode>/``; the
summary over all seeds (Table 3) goes to ``<output>/table3_<mode>.csv``.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor.evaluation import evaluate_hierarchical, evaluate_single, summarize  # noqa: E402
from braintumor.metrics import format_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="hierarchical", choices=["hierarchical", "single"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--edges", default="data/edges")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--input-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    fn = evaluate_hierarchical if args.mode == "hierarchical" else evaluate_single
    results = []
    for seed in args.seeds:
        r = fn(args.edges, args.output, seed, args.input_size, args.batch_size)
        results.append(r)
        print(f"\n=== {args.mode} | seed {seed} ===")
        print(format_report(r))
        if "auc" in r:
            print("AUC: " + ", ".join(f"{k}={v:.3f}" for k, v in r["auc"].items()))
        print(f"classification time: {r['seconds_per_image'] * 1000:.2f} ms / image")

    print(f"\n=== Summary ({args.mode}) ===")
    print(summarize(results, os.path.join(args.output, f"table3_{args.mode}.csv")))


if __name__ == "__main__":
    main()
