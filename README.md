# ARMD-NetX: Multimodal Retinal Disease Classification

Deep learning pipeline for Automated Age-Related Macular Degeneration (ARMD) detection from retinal OCT and fundus images. Published at **IEEE ICCCNT 2025**.

---

## Results

### OCT Images

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|---|---|---|---|---|---|
| VGG16 | 99.27% | 99.38% | 99.07% | 99.22% | 0.9997 |
| VGG19 | 97.66% | 98.12% | 96.91% | 97.51% | 0.9985 |
| AlexNet | 98.10% | 97.85% | 98.15% | 97.99% | 0.9975 |
| ResNet50 | 89.75% | 89.69% | 89.70% | 89.03% | 0.9612 |
| LeNet5 | 95.20% | 95.60% | 93.83% | 94.71% | 0.9897 |
| MobileNetV2 | 98.39% | 98.45% | 98.15% | 98.30% | 0.9991 |
| Custom CNN | 99.31% | 99.11% | 99.37% | 99.24% | 0.9997 |
| **ARMD-NetX** | **99.41%** | **100%** | **99.00%** | **95.00%** | **0.9997** |

### Fundus Images

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
|---|---|---|---|---|---|
| VGG16 | 94.63% | 91.52% | 96.43% | 93.91% | 0.9836 |
| VGG19 | 92.47% | 92.86% | 90.74% | 91.79% | 0.9781 |
| AlexNet | 94.54% | 93.67% | 94.27% | 93.97% | 0.9869 |
| ResNet50 | 81.90% | 83.57% | 74.52% | 78.78% | 0.8853 |
| LeNet5 | 89.66% | 89.03% | 87.90% | 88.46% | 0.9491 |
| MobileNetV2 | 93.10% | 92.36% | 92.36% | 92.36% | 0.9731 |
| Custom CNN | 95.40% | 96.33% | 93.88% | 95.09% | 0.9871 |
| **ARMD-NetX** | **97.70%** | **99.00%** | **97.00%** | **98.00%** | **0.9990** |

ARMD-NetX ensemble (Custom CNN + ResNet50 + VGG16 + EfficientNetB0 + DenseNet121) with meta-learner soft voting achieves **99.41% accuracy / AUC 0.9997** on OCT and **97.70% accuracy / AUC 0.9990** on fundus images.

---

## Repository Structure

```
armd-netx/
├── notebooks/
│   ├── 00_data_preparation.ipynb     # Dataset merging, format conversion, splits
│   ├── 01_preprocessing.ipynb        # Fundus + OCT preprocessing pipeline
│   ├── 02_oct_cnn.ipynb              # Custom CNN — 97.22% test accuracy
│   └── 03_oct_ensemble.ipynb         # 5-model ensemble — 99.41% accuracy
├── src/
│   └── fundus_classification.py      # Transfer learning + GradCAM + ROC
├── paper/
│   └── ICCCNT_8849.pdf               # IEEE ICCCNT 2025 paper
├── data/
│   └── raw/                          # Place dataset here (gitignored)
│       ├── oct/
│       └── fundus/
└── requirements.txt
```

---

## Dataset

**OCTID Dataset** (merged from 8 public sources)

- OCT: 2,728 train / 341 val / 342 test images (Normal vs ARMD)
- Fundus: ARMD, ARMD4x, NORMAL classes

Dataset DOI: [10.34740/kaggle/ds/7394927](https://doi.org/10.34740/kaggle/ds/7394927)

Place downloaded data at `data/raw/oct/` and `data/raw/fundus/`.

---

## Preprocessing

**OCT:**
- Contrast stretching
- Fast Non-Local Means (FNLM) denoising
- Gaussian blur

**Fundus:**
- Bilateral filtering + CLAHE
- Green channel extraction
- Sobel/Canny edge detection
- Gabor filtering
- ADASYN oversampling for class balance

---

## Models

### OCT Custom CNN (`02_oct_cnn.ipynb`)
5-block convolutional architecture trained from scratch on the merged OCTID dataset. Sigmoid focal cross-entropy loss. ReduceLROnPlateau + EarlyStopping.

```
Test Accuracy: 97.22%
Confusion Matrix: [[361, 10], [9, 303]]
```

### OCT Ensemble (`03_oct_ensemble.ipynb`)
Soft-voting ensemble of 5 pretrained models fine-tuned on OCT data. Predictions aggregated via logistic regression meta-learner.

```
Meta-Learner Accuracy: 99.41%
Normal  — Precision: 1.00, Recall: 0.99, F1: 0.95
ARMD    — Precision: 1.00, Recall: 0.99, F1: 0.95
```

### Fundus Pipeline (`src/fundus_classification.py`)
Multi-model transfer learning (ResNet50, DenseNet121, EfficientNetB0, MobileNetV3Large, Custom CNN) with:
- GradCAM visualization
- Comparative ROC curves
- Weighted ensemble inference
- Misclassification analysis

---

## Setup

```bash
git clone https://github.com/KrisDcosta/armd-netx.git
cd armd-netx
pip install -r requirements.txt
```

Run notebooks in order: `00` → `01` → `02` → `03`

---

## Paper

**ARMD-NetX: A Multi-Modal Ensemble Deep Learning Framework for Robust Detection of Age-Related Macular Degeneration**
IEEE ICCCNT 2025 — Paper ID: ICCCNT_8849

See [`paper/ICCCNT_8849.pdf`](paper/ICCCNT_8849.pdf)

---

## Citation

If you use this dataset, please cite:

```bibtex
@misc{saket_lad_bhavisha_chafekar_kris_dcosta_2025,
  title     = {ARMD Combined Dataset (Fundus and OCT)},
  url       = {https://www.kaggle.com/ds/7394927},
  DOI       = {10.34740/KAGGLE/DS/7394927},
  publisher = {Kaggle},
  author    = {Saket Lad and Bhavisha Chafekar and Kris Dcosta},
  year      = {2025}
}
```
