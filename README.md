# Advancing Brain Tumor Diagnosis: A Hybrid Approach Using Edge Detection and Deep Learning

[![Paper](https://img.shields.io/badge/Springer-ICPR%202024-blue.svg)](https://link.springer.com/chapter/10.1007/978-3-031-78201-5_15)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--031--78201--5__15-informational.svg)](https://doi.org/10.1007/978-3-031-78201-5_15)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the paper

> **Ha Anh Vu and Szilárd Vajda**, *Advancing Brain Tumor Diagnosis: A Hybrid Approach Using Edge Detection and Deep Learning*.
> In: Pattern Recognition. ICPR 2024 (27th International Conference on Pattern Recognition, Kolkata, India, 1–5 December 2024),
> Lecture Notes in Computer Science, pp. 226–241. Springer Nature Switzerland, Cham, 2025.
>
> 📄 Paper: <https://link.springer.com/chapter/10.1007/978-3-031-78201-5_15>
> 🔗 DOI: <https://doi.org/10.1007/978-3-031-78201-5_15>

Department of Computer Science, Central Washington University, Ellensburg, WA, USA.

---

## Overview

Brain tumor classification from MRI is hard because glioma and meningioma look alike in 2D slices. This work combines classical image processing with a **two-stage (hierarchical) deep learning classifier**:

1. Every MRI slice is turned into an **edge image** with a pipeline built around the **Canny edge detector**, so the network sees tumor boundaries instead of the whole, noisy scan.
2. A **primary ResNet50** separates **pituitary** tumors from the meta-class **{glioma, meningioma}**.
3. A **secondary ResNet50** separates **glioma** from **meningioma** for the images routed to it.

On the Figshare brain tumor dataset (3,064 T1-weighted contrast-enhanced slices, 233 patients) the hierarchical model reaches **96.54 %** average accuracy over five random 70 / 30 splits, compared with **89 %** for a single 3-class ResNet50.

```
                    ┌──────────────────────┐
 MRI slice  ──────► │ Canny edge pipeline  │ ──► edge image (256×256)
                    └──────────────────────┘             │
                                                         ▼
                                           ┌──────────────────────────┐
                                           │ Primary ResNet50         │
                                           │ pituitary / non-pituitary│
                                           └──────────────────────────┘
                                             │                    │
                                        pituitary           non-pituitary
                                                                  ▼
                                                   ┌───────────────────────────┐
                                                   │ Secondary ResNet50        │
                                                   │ glioma / meningioma       │
                                                   └───────────────────────────┘
```

## Method

### 1. Edge image extraction (Section 3.1)

| Step | Operation | Parameter | Value |
|---|---|---|---|
| 0 | Grayscale + resize | size | 256 × 256 |
| 1 | Noise reduction (Gaussian blur) | kernel size | 5 |
| 2 | Contrast enhancement (BCET) | low / high | 0 / 255 |
| 3 | Segmentation (K-means on intensities) | clusters | 4 (skull, brain tissue, fluid, tumor) |
| 4 | Morphological operations | opening / closing structure | 3 × 3 |
| 5 | Edge detection (Canny) | lower / upper gradient bound | 100 / 200 |

Implemented in [`braintumor/preprocessing.py`](braintumor/preprocessing.py) (`EdgePipeline`). BCET is the Balance Contrast Enhancement Technique (parabolic stretch to a target minimum, maximum and mean).

### 2. Hierarchical classifier (Section 3.2)

* Backbone: **ResNet50** pre-trained on ImageNet (transfer learning), followed by global average pooling, a dense layer, dropout and a softmax output.
* The single-channel edge image is replicated to three channels and normalised inside the model, so a saved model takes the edge image directly.
* Stage 1 is trained on all training images (pituitary vs. glioma + meningioma); stage 2 only on the glioma and meningioma training images.
* At test time an image goes to stage 2 only if stage 1 predicts *non-pituitary*. For ROC curves, class probabilities are combined as
  `P(pit) = p1(pit)`, `P(glioma) = p1(non-pit)·p2(glioma)`, `P(meningioma) = p1(non-pit)·p2(meningioma)`.

Implemented in [`braintumor/models.py`](braintumor/models.py) and [`braintumor/hierarchical.py`](braintumor/hierarchical.py).

### 3. Training (Section 4.3)

| Setting | Value |
|---|---|
| Split | random 70 % train / 30 % test, stratified by class (2,144 / 920 images) |
| Experiments | 5 different random splits (seeds 1–5) |
| Augmentation | real-time shearing, zooming, horizontal flipping; ×6 (2,144 → 12,864 images per epoch) |
| Optimizer | Adam, learning rate 1e-4 |
| Loss | categorical cross-entropy |
| Epochs / batch size | 60 / 32 |
| Framework | TensorFlow / Keras, OpenCV, NumPy, Matplotlib, Seaborn |

## Results reported in the paper

**Table 3 – five random splits** (number of correctly classified test images per class; test set: 428 glioma, 213 meningioma, 279 pituitary)

| Experiment | Glioma | Meningioma | Pituitary | Accuracy (%) |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 421 | 197 | 269 | 96.4 |
| 2 | 424 | 205 | 266 | 97.3 |
| 3 | 420 | 204 | 275 | 97.7 |
| 4 | 425 | 190 | 265 | 95.7 |
| 5 | 412 | 199 | 268 | 95.6 |
| **Average (%)** | **98.2** | **93.4** | **96.3** | **96.54** |

**Table 4 – classification report, experiment 1**

| Class | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|:---:|
| Glioma | 0.95 | 0.98 | 0.97 | 428 |
| Meningioma | 0.96 | 0.92 | 0.94 | 213 |
| Pituitary | 0.99 | 0.96 | 0.98 | 279 |
| Macro avg | 0.97 | 0.96 | 0.96 | 920 |
| Weighted avg | 0.96 | 0.96 | 0.96 | 920 |

A single 3-class ResNet50 on the same edge images reached about 89 %. Edge extraction with Canny took 0.00079 s per image and classification 0.225 s per image on average (Google Colab, Tesla V100).

**Comparison on the same dataset (Table 5, excerpt)**

| Method | Classifier | Acc. (%) | Train / test |
|---|---|:---:|---|
| Shanaka et al. | Deep learning + active contouring | 94.6 | 2,144 / 920 |
| Momina et al. | Mask R-CNN + ResNet50 | 95.9 | 2,144 / 920 |
| **Proposed** | **Canny edge detector + ResNet50 (hierarchical)** | **96.54** | **2,144 / 920** |

See the paper for the full comparison.

## Repository structure

```
BrainTumor-EdgeDetection-DeepLearning/
├── braintumor/                 # Python package
│   ├── config.py               # default hyper-parameters (Table 1, Sec. 4.3)
│   ├── data.py                 # Figshare .mat reader, index.csv
│   ├── preprocessing.py        # Gaussian blur, BCET, K-means, morphology, Canny
│   ├── dataset.py              # tasks, 70/30 split, augmentation, Keras Sequence
│   ├── models.py               # ResNet50 transfer-learning classifier
│   ├── hierarchical.py         # two-stage classifier
│   ├── training.py             # training of one stage
│   ├── evaluation.py           # test-set evaluation, Table 3 summary
│   ├── metrics.py              # metrics, confusion matrix, ROC curves
│   ├── cli.py, utils.py
├── scripts/
│   ├── prepare_dataset.py      # .mat -> PNG + index.csv
│   ├── preprocess.py           # PNG -> edge images
│   ├── train.py                # train primary / secondary / single
│   ├── evaluate.py             # evaluate hierarchical / single models
│   ├── run_experiments.py      # the 5 experiments end to end
│   ├── visualize_pipeline.py   # Fig. 1 and Fig. 2
│   └── predict.py              # inference on new slices
├── tests/                      # unit tests and an end-to-end smoke test
├── data/README.md              # how to obtain the dataset
├── requirements.txt, pyproject.toml, CITATION.cff, LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/BrainTumor-EdgeDetection-DeepLearning.git
cd BrainTumor-EdgeDetection-DeepLearning
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional: pip install -e .
```

Works with TensorFlow 2.12 or later (Keras 2 and Keras 3). A GPU is strongly recommended for training.

## Dataset

The experiments use the brain tumor dataset by Jun Cheng (Figshare):
<https://figshare.com/articles/dataset/brain_tumor_dataset/1512427>

| Tumor class | Patients | MRI slices |
|---|:---:|:---:|
| Meningioma | 82 | 708 |
| Glioma | 91 | 1,426 |
| Pituitary | 60 | 930 |
| **Total** | **233** | **3,064** |

Download the zip archives into `data/raw/` and convert them (see [`data/README.md`](data/README.md)):

```bash
python scripts/prepare_dataset.py --raw data/raw --out data/images
python scripts/preprocess.py --images data/images --out data/edges
```

A copy of the dataset stored as image folders (`<root>/<class>/*.png`) can be used instead:
`python scripts/prepare_dataset.py --from-folders <root> --out data/images`.

## Usage

### Reproduce the five experiments (Table 3)

```bash
python scripts/run_experiments.py --seeds 1 2 3 4 5 --single
```

For each seed this trains the primary and the secondary ResNet50 (and, with `--single`, the 3-class baseline), evaluates on the 30 % test split and finally writes `outputs/table3_hierarchical.csv` (and `outputs/table3_single.csv`).

### Step by step

```bash
# train both stages for split 1
python scripts/train.py --stage primary   --seed 1
python scripts/train.py --stage secondary --seed 1

# (optional) flat 3-class baseline
python scripts/train.py --stage single --seed 1

# evaluate
python scripts/evaluate.py --mode hierarchical --seeds 1
python scripts/evaluate.py --mode single       --seeds 1
```

Useful options (`python scripts/train.py --help`): `--epochs`, `--batch-size`, `--lr`, `--aug-factor`, `--shear`, `--zoom`, `--backbone {resnet50,vgg16,vgg19,inceptionv3}`, `--freeze-backbone`, `--val-fraction`, `--class-weight`.

### Outputs

```
outputs/
├── seed_1/
│   ├── split.json                       # train / test image ids (shared by all stages)
│   ├── primary/   model.keras, history.csv, train_summary.json
│   ├── secondary/ model.keras, history.csv, train_summary.json
│   ├── single/    model.keras, ...
│   ├── eval_hierarchical/
│   │   ├── metrics.json                 # accuracy, per-class counts, AUC, timing
│   │   ├── classification_report.txt    # Table 4
│   │   ├── confusion_matrix.png         # Fig. 8
│   │   ├── roc_curve.png                # Fig. 7
│   │   └── predictions.json
│   └── eval_single/ ...
├── seed_2/ ...
└── table3_hierarchical.csv              # Table 3
```

### Figures of the pipeline

```bash
# Fig. 2: original / enhanced / segmented / edge image
python scripts/visualize_pipeline.py stages --image data/images/glioma/1.png
# Fig. 1: slices and their edge images
python scripts/visualize_pipeline.py grid --images data/images --per-class 2
```

### Inference on new slices

```bash
python scripts/predict.py --run outputs/seed_1 slice1.png slice2.png data/raw/.../123.mat
```

From Python:

```python
import cv2
from braintumor.hierarchical import HierarchicalClassifier
from braintumor import CLASS_NAMES

clf = HierarchicalClassifier.from_files("outputs/seed_1/primary/model.keras",
                                        "outputs/seed_1/secondary/model.keras")
image = cv2.imread("slice.png", cv2.IMREAD_GRAYSCALE)
labels, probs = clf.predict_images([image])
print(CLASS_NAMES[labels[0]], probs[0])
```

## Implementation notes

The paper fixes the parameters listed above. Some details are not reported in it; this code uses the following defaults, all of which can be changed from the command line or in [`braintumor/config.py`](braintumor/config.py):

* **BCET target mean** `E = 110` (the paper gives only the output range 0–255). If the parabola is not monotonic for an image, a linear stretch to [0, 255] is used.
* **K-means** runs on pixel intensities with k-means++ initialisation; the segmented image replaces each pixel by its cluster centre. Morphological opening then closing (3 × 3) is applied before Canny.
* **Augmentation ranges**: shear 0.2°, zoom 0.8–1.2, random horizontal flip — the semantics of Keras' `ImageDataGenerator(shear_range=0.2, zoom_range=0.2, horizontal_flip=True)`, reimplemented with OpenCV so it also works with Keras 3 (where `ImageDataGenerator` was removed). Each epoch contains the original images plus five augmented copies (×6).
* **Classification head**: GAP → Dense(256, ReLU) → Dropout(0.5) → softmax; the whole backbone is fine-tuned.
* **Model selection**: no validation set; the model after the last epoch is kept (`--val-fraction` enables best-epoch selection on a held-out part of the training set).
* **Split**: image-level stratified split, as in the compared works. Slices of one patient can occur in both the training and the test set; for patient-independent evaluation, use a patient-grouped split.
* Timing in `preprocess.py` covers the whole edge pipeline (not only the Canny step).

Because of these choices, GPU non-determinism and the random splits, numbers obtained with this code can differ slightly from those in the paper.

## Tests

```bash
pytest
```

The tests cover the preprocessing steps, the split sizes (2,144 / 920 with 428 / 213 / 279 test images), and an end-to-end run (edge images → both stages → hierarchical evaluation) on small synthetic images.

## Citation

If this work is useful for your research, please cite:

```bibtex
@inproceedings{vu2025advancing,
  author    = {Vu, Ha Anh and Vajda, Szil{\'a}rd},
  title     = {Advancing Brain Tumor Diagnosis: A Hybrid Approach Using Edge Detection and Deep Learning},
  booktitle = {Pattern Recognition. ICPR 2024},
  series    = {Lecture Notes in Computer Science},
  pages     = {226--241},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  year      = {2025},
  doi       = {10.1007/978-3-031-78201-5_15},
  url       = {https://link.springer.com/chapter/10.1007/978-3-031-78201-5_15}
}
```

Please also cite the dataset:

```bibtex
@misc{cheng2017braintumor,
  author       = {Cheng, Jun},
  title        = {Brain Tumor Dataset},
  year         = {2017},
  publisher    = {figshare},
  howpublished = {\url{https://figshare.com/articles/dataset/brain_tumor_dataset/1512427}}
}
```

## License

Released under the [MIT License](LICENSE). The dataset is subject to its own terms on Figshare.

## Contact

* Ha Anh Vu — HaAnh.Vu@cwu.edu
* Szilárd Vajda — Szilard.Vajda@cwu.edu

Department of Computer Science, Central Washington University, Ellensburg, WA 98926, USA.

> This software is for research purposes only and is not a medical device. It must not be used for clinical diagnosis.
