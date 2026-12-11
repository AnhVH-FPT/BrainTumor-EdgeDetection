"""Figures of the image processing pipeline.

    # Fig. 2: original / enhanced / segmented / edge image of one slice
    python scripts/visualize_pipeline.py stages --image data/images/glioma/1000.png

    # Fig. 1: MRI slices and their edge images (n random slices per class)
    python scripts/visualize_pipeline.py grid --images data/images --per-class 2
"""

import argparse
import os
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor import CLASS_NAMES  # noqa: E402
from braintumor.data import read_index  # noqa: E402
from braintumor.preprocessing import EdgePipeline  # noqa: E402


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def stages_figure(image_path: str, out: str) -> None:
    plt = _plt()
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    st = EdgePipeline().stages(image)
    panels = [("Original Image", st.original), ("Enhanced Image", st.enhanced),
              ("Segmented Image", st.segmented), ("Edge Detected Image", st.edges)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def grid_figure(images_root: str, per_class: int, out: str, seed: int) -> None:
    plt = _plt()
    samples = read_index(os.path.join(images_root, "index.csv"))
    rng = random.Random(seed)
    chosen = []
    for c in range(len(CLASS_NAMES)):
        pool = [s for s in samples if s.label == c]
        chosen += rng.sample(pool, min(per_class, len(pool)))
    pipe = EdgePipeline()
    fig, axes = plt.subplots(2, len(chosen), figsize=(2 * len(chosen), 4.2), squeeze=False)
    for j, s in enumerate(chosen):
        st = pipe.stages(cv2.imread(os.path.join(images_root, s.image), cv2.IMREAD_UNCHANGED))
        axes[0, j].imshow(st.original, cmap="gray")
        axes[0, j].set_title(s.class_name, fontsize=8)
        axes[1, j].imshow(st.edges, cmap="gray")
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("stages")
    a.add_argument("--image", required=True)
    a.add_argument("--out", default="figures/pipeline_stages.png")
    b = sub.add_parser("grid")
    b.add_argument("--images", default="data/images")
    b.add_argument("--per-class", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="figures/edge_examples.png")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.cmd == "stages":
        stages_figure(args.image, args.out)
    else:
        grid_figure(args.images, args.per_class, args.out, args.seed)


if __name__ == "__main__":
    main()
