"""Splits, task definitions, augmentation and the Keras data sequence."""

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from . import GLIOMA, MENINGIOMA, PITUITARY
from .config import AugmentConfig
from .data import Sample


# --------------------------------------------------------------------------- #
# Tasks of the hierarchical model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Task:
    name: str
    class_names: Tuple[str, ...]
    # maps a dataset label (0 men, 1 gli, 2 pit) -> task label, or None to drop
    mapping: Dict[int, Optional[int]]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def select(self, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(kept_positions, task_labels)`` for an array of dataset labels."""
        keep, y = [], []
        for i, lab in enumerate(labels):
            t = self.mapping[int(lab)]
            if t is not None:
                keep.append(i)
                y.append(t)
        return np.asarray(keep, dtype=int), np.asarray(y, dtype=int)


# Stage 1: pituitary vs. the meta-class {glioma, meningioma}.
PRIMARY = Task("primary", ("non_pituitary", "pituitary"),
               {MENINGIOMA: 0, GLIOMA: 0, PITUITARY: 1})
# Stage 2: glioma vs. meningioma (trained on non-pituitary images only).
SECONDARY = Task("secondary", ("glioma", "meningioma"),
                 {GLIOMA: 0, MENINGIOMA: 1, PITUITARY: None})
# Baseline: one flat 3-class ResNet50 (89 % in the paper).
SINGLE = Task("single", ("meningioma", "glioma", "pituitary"),
              {MENINGIOMA: 0, GLIOMA: 1, PITUITARY: 2})

TASKS = {t.name: t for t in (PRIMARY, SECONDARY, SINGLE)}


# --------------------------------------------------------------------------- #
# Split and loading
# --------------------------------------------------------------------------- #
def stratified_split(labels: Sequence[int], test_size: float = 0.30,
                     seed: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Random 70 / 30 split, stratified by tumor type (Sec. 4.1)."""
    idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=np.asarray(labels))
    return np.sort(train_idx), np.sort(test_idx)


def load_images(samples: List[Sample], root: str, size: int = 256) -> np.ndarray:
    """Load grayscale images as a ``(N, size, size)`` uint8 array."""
    out = np.empty((len(samples), size, size), dtype=np.uint8)
    for i, s in enumerate(samples):
        path = os.path.join(root, s.image)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        if img.shape != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
        out[i] = img
    return out


# --------------------------------------------------------------------------- #
# Augmentation (shear, zoom, flip) - equivalent to Keras ImageDataGenerator
# --------------------------------------------------------------------------- #
def random_transform(image: np.ndarray, cfg: AugmentConfig,
                     rng: np.random.Generator) -> np.ndarray:
    """Random shear / zoom / flip about the image centre.

    Mirrors ``ImageDataGenerator(shear_range, zoom_range, horizontal_flip)``:
    the shear angle is drawn from ``U(-shear_range, shear_range)`` degrees and
    the zoom factors (x, y) independently from ``U(1 - z, 1 + z)``.
    Nearest-neighbour interpolation keeps the edge map binary.
    """
    h, w = image.shape[:2]
    shear = np.deg2rad(rng.uniform(-cfg.shear_range, cfg.shear_range)) \
        if cfg.shear_range else 0.0
    if cfg.zoom_range:
        zx, zy = rng.uniform(1 - cfg.zoom_range, 1 + cfg.zoom_range, size=2)
    else:
        zx = zy = 1.0

    # Same composition as keras' apply_affine_transform: output -> input map.
    shear_m = np.array([[1, -np.sin(shear), 0], [0, np.cos(shear), 0], [0, 0, 1]])
    zoom_m = np.array([[zx, 0, 0], [0, zy, 0], [0, 0, 1]])
    m = shear_m @ zoom_m
    cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
    offset = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    reset = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    m = offset @ m @ reset
    out = cv2.warpAffine(image, m[:2], (w, h),
                         flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if cfg.horizontal_flip and rng.random() < 0.5:
        out = out[:, ::-1]
    if cfg.vertical_flip and rng.random() < 0.5:
        out = out[::-1, :]
    return np.ascontiguousarray(out)


# --------------------------------------------------------------------------- #
# Keras sequence
# --------------------------------------------------------------------------- #
def _keras_sequence_base():
    import keras  # noqa: WPS433 (import inside function keeps the module light)

    return keras.utils.Sequence


class EdgeSequence(_keras_sequence_base()):
    """Batches of edge images ``(B, H, W, 1)`` float32 in [0, 255] + one-hot labels.

    With ``augment`` set, one epoch contains ``augment.factor`` passes over the
    training set where every pass after the first is randomly transformed,
    i.e. 2,144 originals -> 12,864 images per epoch as in Sec. 4.3.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, num_classes: int,
                 batch_size: int = 32, augment: Optional[AugmentConfig] = None,
                 shuffle: bool = True, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.images = images
        self.labels = np.asarray(labels, dtype=int)
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        factor = augment.factor if augment is not None else 1
        n = len(self.images)
        # (sample index, augmented?) pairs; copy 0 is always the original image
        self.items = [(i, c > 0) for c in range(max(1, factor)) for i in range(n)]
        self.order = np.arange(len(self.items))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.items) / self.batch_size)

    def __getitem__(self, b):
        sel = self.order[b * self.batch_size:(b + 1) * self.batch_size]
        x = np.empty((len(sel),) + self.images.shape[1:] + (1,), dtype=np.float32)
        y = np.zeros((len(sel), self.num_classes), dtype=np.float32)
        for j, k in enumerate(sel):
            i, aug = self.items[k]
            img = self.images[i]
            if aug:
                img = random_transform(img, self.augment, self.rng)
            x[j, ..., 0] = img
            y[j, self.labels[i]] = 1.0
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def as_model_input(images: np.ndarray) -> np.ndarray:
    """``(N, H, W)`` uint8 edge images -> ``(N, H, W, 1)`` float32."""
    return images.astype(np.float32)[..., None]
