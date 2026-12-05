# Diabetic Retinopathy Classification – Ensemble Deep Feature Extraction

A pipeline for 5-class diabetic retinopathy (DR) grading from fundus images. It extracts features with four pretrained deep learning models, exports them to `.mat` files for further processing in MATLAB, and runs a KNN-based baseline classification in Python.

## Classes

| Label | Class |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Models

All models are loaded from [timm](https://github.com/huggingface/pytorch-image-models) with ImageNet-pretrained weights and the classification head removed (`num_classes=0`). Features are taken from the Global Average Pooling output.

| Model | timm name | Feature dimension |
|---|---|---|
| EfficientNet-B3 | `efficientnet_b3` | 1536 |
| ConvNeXt-Small | `convnext_small.fb_in22k` | 768 |
| DenseNet-201 | `densenet201` | 1920 |
| Swin Transformer Tiny | `swin_tiny_patch4_window7_224` | 768 |
| **Combined** | – | **4992** |

## Pipeline

```
Fundus images (384×384)
        │
        ▼
Feature extraction with 4 models
        │
        ├──► Separate .mat file per model
        ├──► Combined .mat file (4992 features)
        │
        ▼
Baseline KNN (k=3, cityblock, 10-fold stratified CV)
        │
        ▼
Figures, tables, python_all_results.mat
        │
        ▼
MATLAB: CWINCA + tKNN + Majority Voting (not included in this repository)
```

## Installation

```bash
git clone https://github.com/<username>/DR-Classification-Pipeline.git
cd DR-Classification-Pipeline
pip install -r requirements.txt
```

A GPU is recommended. The notebook also runs on Google Colab, where Google Drive is mounted automatically.

## Dataset

The dataset is not included in this repository. Images must be organized with one subfolder per class:

```
data/
├── 0/
├── 1/
├── 2/
├── 3/
└── 4/
```

Labels are assigned according to the alphabetical order of the subfolder names, so folder names must sort in class order (No DR → Proliferative). Supported formats: `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`.

The default data directory is `data/`. To use a different directory:

```bash
export DR_DATA_DIR=/path/to/data
```

The dataset name shown in figure titles can be changed with the `DATASET_NAME` variable in the notebook.

## Usage

```bash
jupyter notebook DR_Classification_Pipeline.ipynb
```

Run the cells in order. The main settings are in the configuration cell:

| Parameter | Default |
|---|---|
| `IMAGE_SIZE` | 384 |
| `BATCH_SIZE` | 16 |
| `NUM_WORKERS` | 4 |
| `NUM_FOLDS` | 10 |

## Outputs

All outputs are saved to the `results/` folder.

```
results/
├── figures/
│   ├── Fig1_dataset_distribution
│   ├── Fig2_sample_images
│   ├── Fig3_feature_statistics
│   ├── Fig4_tsne_per_model
│   ├── Fig5_tsne_combined
│   ├── Fig6_gradcam
│   ├── Fig7_model_comparison
│   ├── Fig8_confusion_matrices
│   ├── Fig9_roc_curves
│   ├── Fig10_fold_accuracies
│   ├── Fig11_class_metrics
│   ├── Fig12_feature_correlation
│   └── Fig13_pca_variance
├── mat_files/
│   ├── features_EfficientNetB3.mat
│   ├── features_ConvNeXtSmall.mat
│   ├── features_DenseNet201.mat
│   ├── features_SwinT.mat
│   ├── features_ALL_combined.mat
│   └── python_all_results.mat
└── tables/
    ├── Table1_model_comparison.csv
    ├── Table2_class_metrics.csv
    └── Table3_feature_summary.csv
```

Figures are saved as both `.png` (300 dpi) and `.pdf`.

### .mat file contents

| Variable | Description |
|---|---|
| `X` | Feature matrix (N × D) |
| `y` | Labels (N × 1) |
| `X_efficientnet`, `X_convnext`, `X_densenet`, `X_swin` | Per-model features (in the combined file) |
| `class_names` | Class names |
| `num_classes` | Number of classes |

## Requirements

Python 3.9+ and the packages listed in `requirements.txt`.
