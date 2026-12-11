"""Apply the Canny edge pipeline (Sec. 3.1) to every image of the dataset.

    python scripts/preprocess.py --images data/images --out data/edges

Writes ``data/edges/<class>/<id>.png`` (256 x 256 edge maps), a copy of
``index.csv`` and ``timing.json`` with the mean processing time per image.
"""

import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from braintumor.config import PreprocessConfig  # noqa: E402
from braintumor.data import read_index  # noqa: E402
from braintumor.preprocessing import EdgePipeline  # noqa: E402
from braintumor.utils import save_json  # noqa: E402


def _process(job):
    src, dst, cfg = job
    image = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(src)
    t0 = time.perf_counter()
    edges = EdgePipeline(cfg)(image)
    dt = time.perf_counter() - t0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, edges)
    return dt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--out", default="data/edges")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    d = PreprocessConfig()
    ap.add_argument("--size", type=int, default=d.image_size)
    ap.add_argument("--blur-kernel", type=int, default=d.blur_kernel)
    ap.add_argument("--bcet-mean", type=float, default=d.bcet_mean)
    ap.add_argument("--clusters", type=int, default=d.kmeans_clusters)
    ap.add_argument("--morph-kernel", type=int, default=d.morph_kernel)
    ap.add_argument("--canny-low", type=int, default=d.canny_low)
    ap.add_argument("--canny-high", type=int, default=d.canny_high)
    args = ap.parse_args()

    cfg = PreprocessConfig(image_size=args.size, blur_kernel=args.blur_kernel,
                           bcet_mean=args.bcet_mean, kmeans_clusters=args.clusters,
                           morph_kernel=args.morph_kernel, canny_low=args.canny_low,
                           canny_high=args.canny_high)
    samples = read_index(os.path.join(args.images, "index.csv"))
    jobs = [(os.path.join(args.images, s.image), os.path.join(args.out, s.image), cfg)
            for s in samples]

    os.makedirs(args.out, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        times = []
        for k, dt in enumerate(pool.map(_process, jobs, chunksize=16), 1):
            times.append(dt)
            if k % 500 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}")

    shutil.copy2(os.path.join(args.images, "index.csv"), os.path.join(args.out, "index.csv"))
    save_json({"config": cfg.to_dict(), "n_images": len(times),
               "mean_seconds_per_image": float(np.mean(times)),
               "median_seconds_per_image": float(np.median(times))},
              os.path.join(args.out, "timing.json"))
    print(f"edge images written to {args.out} "
          f"(mean {np.mean(times) * 1000:.2f} ms / image, single process)")


if __name__ == "__main__":
    main()
