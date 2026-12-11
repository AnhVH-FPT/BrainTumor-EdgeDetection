"""ResNet50 classifiers on edge images (Section 3.2).

The network takes a single-channel edge image ``(H, W, 1)`` with values in
[0, 255]. Inside the model the channel is replicated to RGB and normalised the
way ImageNet ResNet50 expects (caffe-style mean subtraction), so saved models
can be applied directly to the output of :class:`braintumor.preprocessing.EdgePipeline`.
"""

import keras
from keras import layers

from .config import TrainConfig

# keras.applications.resnet50.preprocess_input ("caffe" mode): BGR mean.
_IMAGENET_BGR_MEAN = [103.939, 116.779, 123.68]

BACKBONES = {
    "resnet50": keras.applications.ResNet50,
    # Other backbones compared in Sec. 3.2 (ResNet50 performed best).
    "vgg16": keras.applications.VGG16,
    "vgg19": keras.applications.VGG19,
    "inceptionv3": keras.applications.InceptionV3,
}


def build_classifier(num_classes: int, cfg: TrainConfig = None,
                     name: str = "classifier") -> keras.Model:
    """Transfer-learning classifier: backbone -> GAP -> Dense -> Dropout -> softmax."""
    cfg = cfg or TrainConfig()
    size = cfg.input_size
    inputs = keras.Input(shape=(size, size, 1), name="edge_image")
    x = layers.Concatenate(axis=-1, name="gray_to_rgb")([inputs, inputs, inputs])
    if cfg.backbone in ("resnet50", "vgg16", "vgg19"):
        x = layers.Normalization(mean=_IMAGENET_BGR_MEAN, variance=[1.0, 1.0, 1.0],
                                 name="imagenet_norm")(x)
    else:  # inception-style preprocessing: [-1, 1]
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="imagenet_norm")(x)

    backbone = BACKBONES[cfg.backbone](
        include_top=False,
        weights=None if cfg.weights in (None, "", "none") else cfg.weights,
        input_shape=(size, size, 3),
    )
    backbone.trainable = cfg.trainable_backbone
    x = backbone(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if cfg.dense_units:
        x = layers.Dense(cfg.dense_units, activation="relu", name="fc")(x)
    if cfg.dropout:
        x = layers.Dropout(cfg.dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=name)


def compile_classifier(model: keras.Model, learning_rate: float = 1e-4) -> keras.Model:
    """Adam + categorical cross-entropy (Sec. 4.3)."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_classifier(path: str) -> keras.Model:
    return keras.models.load_model(path, compile=False)
