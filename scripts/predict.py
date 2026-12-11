"""Classify MRI slices with a trained hierarchical model.

    python scripts/predict.py --run outputs/seed_1 path/to/slice1.png path/to/slice2.png

Accepts PNG / JPG images or Figshare ``.mat`` files. The edge pipeline is
applied automatically, so pass the original MRI slices.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor import CLASS_NAMES  # noqa: E402
from braintumor.data import read_mat  # noqa: E402
from braintumor.hierarchical import HierarchicalClassifier  # noqa: E402


def load(path: str):
    if path.lower().endswith(".mat"):
        return read_mat(path)[0]
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--run", default="outputs/seed_1",
                    help="folder containing primary/model.keras and secondary/model.keras")
    args = ap.parse_args()

    run = Path(args.run)
    clf = HierarchicalClassifier.from_files(str(run / "primary" / "model.keras"),
                                            str(run / "secondary" / "model.keras"))
    images = [load(p) for p in args.images]
    t0 = time.perf_counter()
    labels, probs = clf.predict_images(images)
    dt = (time.perf_counter() - t0) / len(images)

    for path, lab, p in zip(args.images, labels, probs):
        scores = "  ".join(f"{n}={p[i]:.3f}" for i, n in enumerate(CLASS_NAMES))
        print(f"{path}: {CLASS_NAMES[lab]:<11} [{scores}]")
    print(f"{dt * 1000:.1f} ms / image (edge pipeline + both classifiers)")


if __name__ == "__main__":
    main()
