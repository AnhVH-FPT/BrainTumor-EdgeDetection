"""Train one classifier of the hierarchical model.

    # stage 1: pituitary vs. non-pituitary
    python scripts/train.py --stage primary   --seed 1
    # stage 2: glioma vs. meningioma
    python scripts/train.py --stage secondary --seed 1
    # baseline: flat 3-class ResNet50
    python scripts/train.py --stage single    --seed 1

Models are written to ``<output>/seed_<seed>/<stage>/model.keras``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor.cli import add_train_args, train_config_from_args  # noqa: E402
from braintumor.training import train_stage  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["primary", "secondary", "single"])
    ap.add_argument("--seed", type=int, default=1, help="seed of the 70/30 split")
    add_train_args(ap)
    args = ap.parse_args()
    cfg = train_config_from_args(args, args.seed)
    train_stage(args.stage, args.edges, args.output, cfg, verbose=args.verbose)


if __name__ == "__main__":
    main()
