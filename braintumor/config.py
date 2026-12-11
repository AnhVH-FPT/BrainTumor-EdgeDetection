"""Default hyper-parameters, taken from the paper (Table 1 and Section 4.3)."""

from dataclasses import asdict, dataclass, field


@dataclass
class PreprocessConfig:
    """Image processing pipeline of Section 3.1 / Table 1."""

    image_size: int = 256            # images are resized to 256 x 256 (Sec. 4.3)
    blur_kernel: int = 5             # Gaussian blur, 5 x 5 kernel
    bcet_low: float = 0.0            # BCET output minimum (L)
    bcet_high: float = 255.0         # BCET output maximum (H)
    bcet_mean: float = 110.0         # BCET output mean (E); not given in the paper
    kmeans_clusters: int = 4         # skull, brain tissue, fluid, tumor
    kmeans_attempts: int = 3
    kmeans_seed: int = 0
    morph_kernel: int = 3            # opening / closing structuring element 3 x 3
    canny_low: int = 100             # lower hysteresis threshold
    canny_high: int = 200            # upper hysteresis threshold

    def to_dict(self):
        return asdict(self)


@dataclass
class AugmentConfig:
    """Real-time augmentation (shearing, zooming, flipping), Sec. 4.3.

    The paper used Keras' ImageDataGenerator; the ranges below follow its
    argument semantics (``shear_range`` in degrees, ``zoom_range`` as
    ``[1 - z, 1 + z]``). The exact ranges are not reported in the paper.
    """

    shear_range: float = 0.2             # degrees, as ImageDataGenerator(shear_range=0.2)
    zoom_range: float = 0.2              # scale drawn from [0.8, 1.2]
    horizontal_flip: bool = True
    vertical_flip: bool = False
    factor: int = 6                      # 2,144 training images -> 12,864 per epoch

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainConfig:
    """Training set-up of Section 4.3."""

    backbone: str = "resnet50"
    weights: str = "imagenet"
    input_size: int = 256
    dense_units: int = 256
    dropout: float = 0.5
    trainable_backbone: bool = True
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 1e-4
    test_size: float = 0.30
    val_fraction: float = 0.0            # 0 -> no validation split, keep the last epoch
    class_weight: bool = False
    seed: int = 1
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_dict(self):
        return asdict(self)


# Seeds of the five random 70 / 30 splits (Table 3).
EXPERIMENT_SEEDS = (1, 2, 3, 4, 5)
