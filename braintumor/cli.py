"""Shared command-line options for the training scripts."""

import argparse

from .config import AugmentConfig, TrainConfig


def add_train_args(ap: argparse.ArgumentParser) -> None:
    d, a = TrainConfig(), AugmentConfig()
    ap.add_argument("--edges", default="data/edges", help="folder written by preprocess.py")
    ap.add_argument("--output", default="outputs", help="experiment folder")
    ap.add_argument("--backbone", default=d.backbone,
                    choices=["resnet50", "vgg16", "vgg19", "inceptionv3"])
    ap.add_argument("--weights", default=d.weights, help="'imagenet' or 'none'")
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.learning_rate)
    ap.add_argument("--dense-units", type=int, default=d.dense_units)
    ap.add_argument("--dropout", type=float, default=d.dropout)
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="train only the classification head")
    ap.add_argument("--test-size", type=float, default=d.test_size)
    ap.add_argument("--val-fraction", type=float, default=d.val_fraction,
                    help="hold out part of the training set and keep the best epoch")
    ap.add_argument("--class-weight", action="store_true")
    ap.add_argument("--aug-factor", type=int, default=a.factor,
                    help="epoch size = factor x training images (1 disables augmentation)")
    ap.add_argument("--shear", type=float, default=a.shear_range)
    ap.add_argument("--zoom", type=float, default=a.zoom_range)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--verbose", type=int, default=1)


def train_config_from_args(args, seed: int) -> TrainConfig:
    return TrainConfig(
        backbone=args.backbone,
        weights=args.weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        dense_units=args.dense_units,
        dropout=args.dropout,
        trainable_backbone=not args.freeze_backbone,
        test_size=args.test_size,
        val_fraction=args.val_fraction,
        class_weight=args.class_weight,
        seed=seed,
        augment=AugmentConfig(shear_range=args.shear, zoom_range=args.zoom,
                              horizontal_flip=not args.no_flip, factor=args.aug_factor),
    )
