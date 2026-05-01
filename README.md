# ARMD-NetX: Multimodal Retinal Disease Classification

Deep learning pipeline for Automated Age-Related Macular Degeneration (ARMD) detection from retinal OCT and fundus images. Published at **IEEE ICCCNT 2025**.

---

## Results

| Model | Modality | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Custom CNN | OCT | 97.22% | 0.97 | 0.97 | 0.97 |
| Ensemble (5-model) | OCT | 98.83% | 0.99 | 0.99 | 0.99 |
| ResNet50 | Fundus | — | — | — | — |
| DenseNet121 | Fundus | — | — | — | — |
| EfficientNetB0 | Fundus | — | — | — | — |
| MobileNetV3Large | Fundus | — | — | — | — |
| Custom CNN | Fundus | — | — | — | — |

Ensemble classifier (Custom CNN + ResNet50 + VGG16 + EfficientNetB0 + DenseNet121) with logistic regression meta-learner achieves **98.83% accuracy** and **AUC 0.9997** on the held-out OCT test set.

---

## Repository Structure

```
armd-netx/
├── notebooks/
│   ├── 00_data_preparation.ipynb     # Dataset merging, format conversion, splits
│   ├── 01_preprocessing.ipynb        # Fundus + OCT preprocessing pipeline
│   ├── 02_oct_cnn.ipynb              # Custom CNN — 97.22% test accuracy
│   └── 03_oct_ensemble.ipynb         # 5-model ensemble — 98.83% accuracy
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
Meta-Learner Accuracy: 98.83%
Normal  — Precision: 0.99, Recall: 0.99, F1: 0.99
ARMD    — Precision: 0.99, Recall: 0.99, F1: 0.99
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

**Detection and Analysis of Retinal Disease via Deep Learning on OCT and Fundus Images**
IEEE ICCCNT 2025 — Paper ID: ICCCNT_8849

See [`paper/ICCCNT_8849.pdf`](paper/ICCCNT_8849.pdf)

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{dcosta2025armdnetx,
  title     = {Detection and Analysis of Retinal Disease via Deep Learning on OCT and Fundus Images},
  author    = {Dcosta, Kris and others},
  booktitle = {IEEE International Conference on Computing, Communication and Networking Technologies (ICCCNT)},
  year      = {2025}
}
```
