# AI-Generated vs Real Image Detection

This repository contains a reproducible deep learning pipeline for binary image
classification: **AI-generated** (`fake`) vs **real** (`real`) images.

The project compares a pretrained **ResNet18 baseline** with an improved
**ResNet18 + Efficient Channel Attention (ECA)** model. It includes dataset
quality checks, preprocessing, training, hyperparameter tuning, model
comparison, statistical testing, and visual analysis.

## Final controlled result

Using the full dataset and layer4 fine-tuning for 5 epochs:

| Model | Accuracy | Precision(fake) | Recall(fake) | F1(fake) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ResNet18 baseline | 0.8637 | 0.7931 | 0.9667 | 0.8714 | 0.9556 |
| ResNet18 + ECA | **0.8984** | **0.8420** | **0.9692** | **0.9011** | **0.9716** |

McNemar test for the controlled comparison:

- Baseline correct / ECA wrong: `620`
- Baseline wrong / ECA correct: `1376`
- p-value: `1.23e-65`

This means the ECA model corrected substantially more baseline mistakes than
the reverse, and the difference in paired predictions was statistically
significant.

## Dataset

Expected dataset structure:

```text
ddata/
+-- train/
|   +-- fake/
|   `-- real/
+-- val/
|   +-- fake/
|   `-- real/
`-- test/
    +-- fake/
    `-- real/
```

Dataset used in the final run:

| Split | Fake | Real | Total |
|---|---:|---:|---:|
| Train | 33,276 | 39,052 | 72,328 |
| Validation | 8,318 | 9,763 | 18,081 |
| Test | 10,399 | 11,377 | 21,776 |
| Total | 51,993 | 60,192 | 112,185 |

Dataset quality check result:

- Corrupted images: `0`
- Duplicate images: `0`
- Main formats: `.jpg`, `.png`
- Median image size: `256 x 256`

## Project structure

```text
.
+-- scripts/
|   +-- train_baseline.py
|   +-- train_attention.py
|   +-- compare_models.py
|   +-- grid_search.py
|   +-- check_dataset_quality.py
|   +-- create_sample_dataset.py
|   +-- visualize_error_cases.py
|   +-- visualize_frequency_examples.py
|   +-- visualize_gradcam.py
|   `-- visualize_preprocessing_examples.py
+-- src/
|   +-- data/
|   |   +-- dataset.py
|   |   +-- split_data.py
|   |   `-- transforms.py
|   +-- evaluation/
|   |   +-- evaluate.py
|   |   `-- plots.py
|   +-- models/
|   |   +-- attention_resnet.py
|   |   +-- baseline_resnet.py
|   |   `-- eca.py
|   `-- training/
|       `-- trainer.py
+-- notebooks/
|   `-- 03_kaggle_formal_pipeline_baseline_vs_eca.ipynb
+-- docs/
|   `-- figures/
`-- report/
```

## Environment setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

At minimum, the project requires:

- Python 3.10+
- PyTorch
- torchvision
- scikit-learn
- pandas
- matplotlib
- seaborn
- tqdm

For full training, a GPU runtime is recommended. The final experiments were run
on Kaggle with CUDA enabled.

## Preprocessing

Training transform:

- Resize to `224 x 224`
- Random horizontal flip
- Random rotation
- Convert to tensor
- Normalize using ImageNet mean and standard deviation

Validation/test transform:

- Resize to `224 x 224`
- Convert to tensor
- Normalize using ImageNet mean and standard deviation

Optional exploratory transform:

- `TRANSFORM_MODE=fft_highpass`

## Reproducible pipeline

All scripts are controlled using environment variables. This keeps experiments
reproducible without modifying code for each run.

### 1. Dataset quality check

PowerShell:

```powershell
$env:DATA_DIR="G:\My Drive\Master of AI ML\Semester01-2026\Deep learning\Deep learning Assignment\datasets\ddata"
$env:OUTPUT_DIR="outputs\dataset_quality"
$env:CHECK_DUPLICATES="false"

python scripts\check_dataset_quality.py
```

Kaggle:

```python
import os

os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/dataset_quality"
os.environ["CHECK_DUPLICATES"] = "false"

!python scripts/check_dataset_quality.py
```

### 2. Train baseline ResNet18

PowerShell:

```powershell
$env:DATA_DIR="data\sample"
$env:MODEL_NAME="resnet18"
$env:EPOCHS="5"
$env:BATCH_SIZE="32"
$env:NUM_WORKERS="0"
$env:LEARNING_RATE="5e-5"
$env:FINE_TUNE_LAYER4="true"
$env:TRANSFORM_MODE="rgb"
$env:SAVE_PATH="outputs\checkpoints\best_resnet18_layer4_5ep.pth"
$env:OUTPUT_DIR="outputs\figures_layer4_5ep"

python scripts\train_baseline.py
```

Kaggle:

```python
import os

os.environ["DATA_DIR"] = DATA_DIR
os.environ["MODEL_NAME"] = "resnet18"
os.environ["EPOCHS"] = "5"
os.environ["BATCH_SIZE"] = "32"
os.environ["NUM_WORKERS"] = "2"
os.environ["LEARNING_RATE"] = "5e-5"
os.environ["FINE_TUNE_LAYER4"] = "true"
os.environ["TRANSFORM_MODE"] = "rgb"
os.environ["SAVE_PATH"] = "/kaggle/working/final_pipeline_outputs/checkpoints/best_resnet18_layer4_5ep.pth"
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/figures_layer4_5ep"
os.environ.pop("CHECKPOINT_PATH", None)

!python scripts/train_baseline.py
```

### 3. Train ResNet18 + ECA

PowerShell:

```powershell
$env:DATA_DIR="data\sample"
$env:MODEL_NAME="resnet18"
$env:EPOCHS="5"
$env:BATCH_SIZE="32"
$env:NUM_WORKERS="0"
$env:LEARNING_RATE="5e-5"
$env:FINE_TUNE_LAYER4="true"
$env:TRANSFORM_MODE="rgb"
$env:SAVE_PATH="outputs\checkpoints\best_eca_resnet18_layer4_5ep.pth"
$env:OUTPUT_DIR="outputs\figures_layer4_5ep"

python scripts\train_attention.py
```

Kaggle:

```python
import os

os.environ["DATA_DIR"] = DATA_DIR
os.environ["MODEL_NAME"] = "resnet18"
os.environ["EPOCHS"] = "5"
os.environ["BATCH_SIZE"] = "32"
os.environ["NUM_WORKERS"] = "2"
os.environ["LEARNING_RATE"] = "5e-5"
os.environ["FINE_TUNE_LAYER4"] = "true"
os.environ["TRANSFORM_MODE"] = "rgb"
os.environ["SAVE_PATH"] = "/kaggle/working/final_pipeline_outputs/checkpoints/best_eca_resnet18_layer4_5ep.pth"
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/figures_layer4_5ep"
os.environ.pop("CHECKPOINT_PATH", None)

!python scripts/train_attention.py
```

### 4. Compare baseline and ECA

```python
import os

os.environ["DATA_DIR"] = DATA_DIR
os.environ["MODEL_NAME"] = "resnet18"
os.environ["BATCH_SIZE"] = "32"
os.environ["NUM_WORKERS"] = "2"
os.environ["EPOCHS"] = "5"
os.environ["LEARNING_RATE"] = "5e-5"
os.environ["TRANSFORM_MODE"] = "rgb"
os.environ["FINE_TUNE_LAYER4"] = "true"
os.environ["BASELINE_CHECKPOINT"] = "/kaggle/working/final_pipeline_outputs/checkpoints/best_resnet18_layer4_5ep.pth"
os.environ["ECA_CHECKPOINT"] = "/kaggle/working/final_pipeline_outputs/checkpoints/best_eca_resnet18_layer4_5ep.pth"
os.environ["ANALYSIS_DIR"] = "/kaggle/working/final_pipeline_outputs/analysis_layer4_5ep"

!python scripts/compare_models.py
```

Outputs:

```text
analysis_layer4_5ep/
+-- analysis_report.json
+-- model_comparison_summary.csv
+-- test_predictions.csv
+-- roc_curve.png
+-- precision_recall_curve.png
+-- probability_density.png
+-- baseline_resnet18_confusion_matrix.png
`-- eca_resnet18_confusion_matrix.png
```

### 5. Grid search

The grid-search script trains multiple combinations and ranks them using
validation accuracy.

```python
import os

os.environ["DATA_DIR"] = DATA_DIR
os.environ["GRID_OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/grid_search_layer4"
os.environ["NUM_WORKERS"] = "2"
os.environ["SEED"] = "42"
os.environ["GRID_MODELS"] = "baseline,eca"
os.environ["GRID_MODEL_NAMES"] = "resnet18"
os.environ["GRID_LEARNING_RATES"] = "1e-4,5e-5"
os.environ["GRID_BATCH_SIZES"] = "32"
os.environ["GRID_EPOCHS"] = "6,8"
os.environ["GRID_FINE_TUNE_LAYER4"] = "true"
os.environ["GRID_TRANSFORM_MODES"] = "rgb"
os.environ["EARLY_STOPPING_PATIENCE"] = "3"
os.environ["EVALUATE_TEST_EACH_TRIAL"] = "false"
os.environ["GRID_SAVE_FIGURES"] = "true"

!python scripts/grid_search.py
```

Grid-search trials used in the final analysis:

| Trial | Model | LR | Epochs | Best Val Acc |
|---:|---|---:|---:|---:|
| 1 | Baseline | 1e-4 | 6 | 0.9795 |
| 2 | Baseline | 1e-4 | 8 | 0.9791 |
| 3 | Baseline | 5e-5 | 6 | 0.9787 |
| 4 | Baseline | 5e-5 | 8 | 0.9814 |
| 5 | ECA | 1e-4 | 6 | 0.9825 |
| 6 | ECA | 1e-4 | 8 | 0.9844 |
| 7 | ECA | 5e-5 | 6 | 0.9778 |
| 8 | ECA | 5e-5 | 8 | 0.9800 |

Grid-search output files:

```text
grid_search_layer4/
+-- checkpoints/
+-- figures/
+-- grid_search_results.csv
+-- grid_search_results_ranked.csv
+-- grid_search_results.json
`-- best_model_test_results.json
```

### 6. Visual analysis

Generate FFT high-pass examples:

```python
os.environ["DATA_DIR"] = DATA_DIR
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/frequency_examples"

!python scripts/visualize_frequency_examples.py
```

Generate baseline/ECA error cases:

```python
os.environ["DATA_DIR"] = DATA_DIR
os.environ["PREDICTIONS_CSV"] = "/kaggle/working/final_pipeline_outputs/analysis_layer4_5ep/test_predictions.csv"
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/error_cases_layer4_5ep"

!python scripts/visualize_error_cases.py
```

Generate Grad-CAM:

```python
os.environ["DATA_DIR"] = DATA_DIR
os.environ["MODEL_TYPE"] = "eca"
os.environ["MODEL_NAME"] = "resnet18"
os.environ["CHECKPOINT_PATH"] = "/kaggle/working/final_pipeline_outputs/checkpoints/best_eca_resnet18_layer4_5ep.pth"
os.environ["OUTPUT_DIR"] = "/kaggle/working/final_pipeline_outputs/gradcam_eca_layer4_5ep"
os.environ["FINE_TUNE_LAYER4"] = "true"
os.environ["TRANSFORM_MODE"] = "rgb"

!python scripts/visualize_gradcam.py
```

Generate preprocessing examples:

```powershell
$env:DATA_DIR="data"
$env:OUTPUT_DIR="outputs\preprocessing_examples"
$env:IMAGE_PATH="data\raw\fake_000026.jpg"

python scripts\visualize_preprocessing_examples.py
```

## Local smoke test with a small subset

If the full dataset is too large for local testing, create a small subset first:

```powershell
python scripts\create_sample_dataset.py --source "C:\path\to\ddata" --output data\sample --images-per-class 20
```

Then run a quick baseline test:

```powershell
$env:DATA_DIR="data\sample"
$env:EPOCHS="1"
$env:BATCH_SIZE="8"
$env:NUM_WORKERS="0"

python scripts\train_baseline.py
```

## Kaggle notebook

The notebook below provides an end-to-end Kaggle workflow:

```text
notebooks/03_kaggle_formal_pipeline_baseline_vs_eca.ipynb
```

It includes:

- repository clone/update
- dataset discovery
- dataset quality checks
- optional grid search
- baseline and ECA training
- model comparison
- visual analysis
- zip output packaging

## Packaging outputs

Kaggle:

```python
ZIP_PATH = "/kaggle/working/final_ai_detection_outputs.zip"
!cd /kaggle/working && zip -qr "$ZIP_PATH" final_pipeline_outputs
print("Saved:", ZIP_PATH)
```

## Notes on reproducibility

- Use the same train/validation/test split.
- Use the same checkpoint paths when comparing models.
- Use validation results for hyperparameter selection.
- Use the test set only for final reporting.
- Record all key settings: model, learning rate, epochs, batch size,
  fine-tuning mode, transform mode, and checkpoint path.
- The `compare_models.py` script saves both metrics and predictions, making
  follow-up error analysis reproducible.

## References

Key methods used in this project:

- ResNet transfer learning
- Efficient Channel Attention (ECA)
- ROC-AUC and precision-recall evaluation
- McNemar paired model comparison
- Grad-CAM visual explanation
