"""Smoke test: preprocess -> train both stages -> hierarchical evaluation.

Uses tiny synthetic images, a 64 x 64 input, random weights and one epoch so
it runs on a CPU in about a minute. It checks the plumbing, not accuracy.
"""

import os

import cv2
import numpy as np
import pytest

keras = pytest.importorskip("keras")

from braintumor import CLASS_NAMES  # noqa: E402
from braintumor.config import AugmentConfig, TrainConfig  # noqa: E402
from braintumor.data import Sample, write_index  # noqa: E402
from braintumor.evaluation import evaluate_hierarchical, evaluate_single  # noqa: E402
from braintumor.hierarchical import HierarchicalClassifier  # noqa: E402
from braintumor.models import build_classifier  # noqa: E402
from braintumor.preprocessing import EdgePipeline  # noqa: E402
from braintumor.training import train_stage  # noqa: E402

from .test_preprocessing import synthetic_mri  # noqa: E402


def test_model_shapes():
    m = build_classifier(2, TrainConfig(input_size=64, weights="none"))
    assert m.input_shape == (None, 64, 64, 1)
    assert m.output_shape == (None, 2)


@pytest.fixture(scope="module")
def edge_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("edges")
    pipe = EdgePipeline()
    samples = []
    for i in range(30):
        label = i % 3
        s = Sample(id=str(i), image=f"{CLASS_NAMES[label]}/{i}.png", label=label)
        os.makedirs(root / CLASS_NAMES[label], exist_ok=True)
        cv2.imwrite(str(root / s.image), pipe(synthetic_mri(256, seed=i)))
        samples.append(s)
    write_index(samples, str(root / "index.csv"))
    return str(root)


def test_train_and_evaluate(edge_dataset, tmp_path):
    cfg = TrainConfig(input_size=64, weights="none", epochs=1, batch_size=8,
                      dense_units=16, seed=3,
                      augment=AugmentConfig(factor=2))
    out = str(tmp_path / "outputs")
    for stage in ("primary", "secondary", "single"):
        assert os.path.exists(train_stage(stage, edge_dataset, out, cfg, verbose=0))

    r = evaluate_hierarchical(edge_dataset, out, seed=3, input_size=64, batch_size=8)
    assert r["n_test"] == 9
    assert 0.0 <= r["accuracy"] <= 1.0
    assert os.path.exists(os.path.join(out, "seed_3", "eval_hierarchical", "roc_curve.png"))
    assert evaluate_single(edge_dataset, out, seed=3, input_size=64, batch_size=8)["n_test"] == 9


def test_hierarchical_probabilities_sum_to_one(edge_dataset, tmp_path):
    cfg = TrainConfig(input_size=64, weights="none", dense_units=8)
    clf = HierarchicalClassifier(build_classifier(2, cfg), build_classifier(2, cfg))
    x = np.random.default_rng(0).integers(0, 2, (4, 64, 64)).astype(np.uint8) * 255
    p = clf.predict_proba(x)
    assert p.shape == (4, 3)
    np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-5)
    assert clf.predict(x).shape == (4,)
