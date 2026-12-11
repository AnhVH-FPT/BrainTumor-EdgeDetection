"""Training of one stage (primary / secondary) or of the flat 3-class baseline."""

import os
import time
from typing import List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from .config import TrainConfig
from .data import Sample, read_index
from .dataset import TASKS, EdgeSequence, as_model_input, load_images, stratified_split
from .utils import load_json, save_json, set_seed


def run_dir_for(output_dir: str, seed: int) -> str:
    return os.path.join(output_dir, f"seed_{seed}")


def get_split(samples: List[Sample], run_dir: str, seed: int,
              test_size: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
    """Create (or reload) the 70 / 30 split of one experiment.

    The split is stored as ``split.json`` (sample ids) so that both stages and
    the evaluation use exactly the same test images.
    """
    path = os.path.join(run_dir, "split.json")
    ids = [s.id for s in samples]
    if os.path.exists(path):
        split = load_json(path)
        pos = {sid: i for i, sid in enumerate(ids)}
        return (np.array([pos[i] for i in split["train"]]),
                np.array([pos[i] for i in split["test"]]))
    labels = [s.label for s in samples]
    train_idx, test_idx = stratified_split(labels, test_size, seed)
    save_json({"seed": seed, "test_size": test_size,
               "train": [ids[i] for i in train_idx],
               "test": [ids[i] for i in test_idx]}, path)
    return train_idx, test_idx


def train_stage(stage: str, edges_root: str, output_dir: str,
                cfg: Optional[TrainConfig] = None, index_path: Optional[str] = None,
                verbose: int = 1) -> str:
    """Train one classifier and return the path of the saved ``.keras`` model."""
    import keras

    from .models import build_classifier, compile_classifier

    cfg = cfg or TrainConfig()
    task = TASKS[stage]
    set_seed(cfg.seed)

    samples = read_index(index_path or os.path.join(edges_root, "index.csv"))
    run_dir = run_dir_for(output_dir, cfg.seed)
    train_idx, _ = get_split(samples, run_dir, cfg.seed, cfg.test_size)

    labels = np.array([samples[i].label for i in train_idx])
    keep, y = task.select(labels)
    train_samples = [samples[train_idx[k]] for k in keep]
    x = load_images(train_samples, edges_root, cfg.input_size)

    val_data = None
    if cfg.val_fraction > 0:
        tr, va = train_test_split(np.arange(len(y)), test_size=cfg.val_fraction,
                                  random_state=cfg.seed, stratify=y)
        val_data = (as_model_input(x[va]),
                    keras.utils.to_categorical(y[va], task.num_classes))
        x, y = x[tr], y[tr]

    class_weight = None
    if cfg.class_weight:
        w = compute_class_weight("balanced", classes=np.arange(task.num_classes), y=y)
        class_weight = {i: float(v) for i, v in enumerate(w)}

    stage_dir = os.path.join(run_dir, stage)
    os.makedirs(stage_dir, exist_ok=True)
    counts = {task.class_names[c]: int((y == c).sum()) for c in range(task.num_classes)}
    print(f"[{stage}] seed={cfg.seed} train images={len(y)} {counts} "
          f"-> {len(y) * cfg.augment.factor} per epoch after augmentation")

    train_seq = EdgeSequence(x, y, task.num_classes, cfg.batch_size,
                             augment=cfg.augment if cfg.augment.factor > 1 else None,
                             shuffle=True, seed=cfg.seed)

    model = build_classifier(task.num_classes, cfg, name=f"{stage}_resnet50")
    compile_classifier(model, cfg.learning_rate)

    model_path = os.path.join(stage_dir, "model.keras")
    callbacks = [keras.callbacks.CSVLogger(os.path.join(stage_dir, "history.csv"))]
    if val_data is not None:
        callbacks.append(keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", save_best_only=True))

    start = time.time()
    history = model.fit(train_seq, validation_data=val_data, epochs=cfg.epochs,
                        class_weight=class_weight, callbacks=callbacks, verbose=verbose)
    elapsed = time.time() - start
    if val_data is None:
        model.save(model_path)

    save_json({"stage": stage, "class_names": task.class_names,
               "train_counts": counts, "train_seconds": elapsed,
               "config": cfg.to_dict(),
               "history": {k: [float(v) for v in vals]
                           for k, vals in history.history.items()}},
              os.path.join(stage_dir, "train_summary.json"))
    print(f"[{stage}] saved {model_path} ({elapsed / 60:.1f} min)")
    return model_path
