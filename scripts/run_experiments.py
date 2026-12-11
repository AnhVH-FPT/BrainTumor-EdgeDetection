"""Reproduce the five experiments of Table 3 end to end.

For each seed: create the 70 / 30 split, train the primary and the secondary
ResNet50, evaluate the hierarchical model on the test set. With ``--single``
the flat 3-class baseline is trained and evaluated as well.

    python scripts/run_experiments.py --seeds 1 2 3 4 5 --single
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor.cli import add_train_args, train_config_from_args  # noqa: E402
from braintumor.evaluation import evaluate_hierarchical, evaluate_single, summarize  # noqa: E402
from braintumor.metrics import format_report  # noqa: E402
from braintumor.training import run_dir_for, train_stage  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--single", action="store_true", help="also run the 3-class baseline")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not retrain a stage whose model.keras already exists")
    add_train_args(ap)
    args = ap.parse_args()

    stages = ["primary", "secondary"] + (["single"] if args.single else [])
    hier, single = [], []
    for seed in args.seeds:
        cfg = train_config_from_args(args, seed)
        for stage in stages:
            path = os.path.join(run_dir_for(args.output, seed), stage, "model.keras")
            if args.skip_existing and os.path.exists(path):
                print(f"[{stage}] seed={seed}: found {path}, skipping")
                continue
            train_stage(stage, args.edges, args.output, cfg, verbose=args.verbose)

        r = evaluate_hierarchical(args.edges, args.output, seed, cfg.input_size, cfg.batch_size)
        hier.append(r)
        print(f"\n=== hierarchical | seed {seed} ===\n{format_report(r)}")
        if args.single:
            r = evaluate_single(args.edges, args.output, seed, cfg.input_size, cfg.batch_size)
            single.append(r)
            print(f"\n=== single | seed {seed} ===\n{format_report(r)}")

    print("\n=== Table 3: hierarchical model ===")
    print(summarize(hier, os.path.join(args.output, "table3_hierarchical.csv")))
    if single:
        print("\n=== Single 3-class classifier ===")
        print(summarize(single, os.path.join(args.output, "table3_single.csv")))


if __name__ == "__main__":
    main()
