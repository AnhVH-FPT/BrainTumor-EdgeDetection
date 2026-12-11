import numpy as np
import pytest

from braintumor.config import AugmentConfig, PreprocessConfig
from braintumor.dataset import PRIMARY, SECONDARY, random_transform, stratified_split
from braintumor.preprocessing import EdgePipeline, bcet, kmeans_segment, to_uint8


def synthetic_mri(size=512, seed=0):
    """Dark background, bright skull ring, grey brain and a bright round 'tumor'."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    img = np.zeros((size, size), np.float64)
    img[r < 0.45 * size] = 900
    img[r < 0.40 * size] = 450
    img[np.hypot(yy - 0.4 * size, xx - 0.6 * size) < 0.08 * size] = 1200
    img += rng.normal(0, 25, img.shape)
    return img.astype(np.int16)


def test_bcet_hits_target_range_and_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(90, 30, (128, 128)).clip(20, 200).astype(np.uint8)
    y = bcet(x, 0, 255, 110)
    assert y.dtype == np.uint8
    assert y.min() == 0 and y.max() == 255
    assert abs(float(y.mean()) - 110) < 2


def test_bcet_falls_back_to_linear_stretch():
    # target mean far from the input mean -> parabola not monotonic on [l, h]
    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, 20.0, (128, 128)).clip(0, 255).astype(np.uint8)
    y = bcet(x, 0, 255, 110)
    assert y.min() == 0 and y.max() == 255
    order = np.argsort(x.ravel(), kind="stable")
    assert (np.diff(y.ravel()[order].astype(int)) >= 0).all()


def test_bcet_constant_image():
    assert (bcet(np.full((8, 8), 7, np.uint8)) == 0).all()


def test_kmeans_has_k_levels():
    img = to_uint8(synthetic_mri(128))
    seg = kmeans_segment(img, k=4)
    assert seg.shape == img.shape
    assert len(np.unique(seg)) <= 4


def test_pipeline_outputs_binary_edges():
    stages = EdgePipeline(PreprocessConfig()).stages(synthetic_mri())
    assert stages.edges.shape == (256, 256)
    assert set(np.unique(stages.edges)) <= {0, 255}
    assert (stages.edges > 0).any()


def test_augmentation_keeps_shape_and_values():
    img = (np.random.default_rng(0).random((64, 64)) > 0.9).astype(np.uint8) * 255
    out = random_transform(img, AugmentConfig(shear_range=10, zoom_range=0.2),
                           np.random.default_rng(1))
    assert out.shape == img.shape
    assert set(np.unique(out)) <= {0, 255}


def test_stratified_split_matches_paper_sizes():
    labels = [0] * 708 + [1] * 1426 + [2] * 930
    tr, te = stratified_split(labels, 0.30, seed=1)
    assert len(tr) == 2144 and len(te) == 920
    counts = np.bincount(np.asarray(labels)[te])
    assert abs(counts[0] - 213) <= 1 and abs(counts[1] - 428) <= 1 and abs(counts[2] - 279) <= 1


@pytest.mark.parametrize("task,expected", [
    (PRIMARY, ([0, 1, 2], [0, 0, 1])),
    (SECONDARY, ([0, 1], [1, 0])),
])
def test_task_mapping(task, expected):
    keep, y = task.select(np.array([0, 1, 2]))
    assert keep.tolist() == expected[0] and y.tolist() == expected[1]
