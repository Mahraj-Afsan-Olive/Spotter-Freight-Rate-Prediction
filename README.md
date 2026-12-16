# Freight Rate Prediction

**Spotter — Machine Learning Engineer Assessment**

**Author:** Mahraj Afsan Olive

## Overview

This project develops a supervised machine learning solution for predicting freight transportation rates in USD. The objective is to estimate the total freight rate for 12,000 unlabeled shipments and generate daily predictions for a fixed shipment throughout December 2025.

The solution combines robust regression, gradient boosting, domain-informed feature engineering, and city-aware ensemble routing. Particular attention is given to temporal generalization, data quality, unfamiliar shipment locations, and reproducibility.

## Dataset

| Dataset | Records | Purpose |
|---|---:|---|
| `train_test.csv` | 48,000 | Labeled development data |
| `validation.csv` | 12,000 | Final prediction inputs |
| `validation_predictions_template.csv` | 12,000 | Submission template |
| `december_chart_inputs.csv` | 31 | Fixed December prediction inputs |

The labeled development data covers January–October 2025, while the official validation data covers November–December 2025.

The supplied assessment datasets are not distributed with this repository. Place the original files in the `data/` directory before running the solution.

## Methodology

The development process consists of:

1. Exploratory data analysis and data-quality assessment.
2. Leakage-aware preprocessing and chronological validation.
3. Linear and robust regression baselines.
4. Temporal, nonlinear distance, and equipment-interaction feature engineering.
5. Distance-weighted rate-per-mile regression.
6. Comparative evaluation of Huber, XGBoost, and CatBoost models.
7. Simulated unseen-city generalization experiments.
8. Ensemble optimization and conditional model routing.
9. Final training, prediction generation, and reproducibility verification.

The `quote_signal` feature was excluded because of its unstable relationship with the target and uncertain availability and provenance. Market-index features were excluded from the final predictors following unfavorable temporal generalization results.

## Final Model Architecture

The final solution is implemented as `CityAwareFreightEnsemble`, which contains three regression models trained using distance-weighted rate-per-mile targets.

| Shipment category | Prediction configuration |
|---|---|
| Known pickup and delivery cities | 50% Core Huber + 50% XGBoost |
| Unseen pickup or delivery city | 50% Geographical Huber + 50% XGBoost |

The routing mechanism determines city availability using the locations observed during training. The final prediction is expressed as the total freight rate in USD.

The December prediction task uses the known-city ensemble because both shipment locations are represented in the historical training data.

## Internal Evaluation Results

Chronological evaluation was performed using two forward-looking evaluation windows. Additional city-holdout experiments were conducted to assess generalization to unfamiliar locations.

| Evaluation | MAE (USD) | RMSE (USD) | R² | WAPE |
|---|---:|---:|---:|---:|
| July–August | 103.4272 | 622.8723 | 0.8254 | 4.3504% |
| September–October | 98.0197 | 630.9033 | 0.8291 | 4.0970% |
| City Holdout A | 101.0488 | 631.5417 | 0.8287 | 4.2237% |
| City Holdout B | 98.9918 | 631.1920 | 0.8289 | 4.1377% |

The chronological evaluations represent the core ensemble, while the city-holdout experiments evaluate the complete city-aware architecture.

The selected core ensemble achieved approximately 61.85% lower MAE than the median rate-per-mile baseline in the September–October evaluation window.

These results represent internal development experiments. Official validation labels are unavailable, and final validation performance is determined by Spotter after submission.

## Repository Structure

```
spotter-freight-rate-prediction/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baseline_modeling.ipynb
│   ├── 04_feature_engineering.ipynb
│   └── 05_advanced_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── features.py
│   ├── models.py
│   └── ensemble.py
├── train_predict.py
├── requirements.txt
├── requirements-lock.txt
├── README.md
└── .gitignore
```

The following directories and files are required or generated locally:

- `data/` — Original assessment datasets.
- `score.py` — Official scoring script supplied by Spotter.
- `scorer_results/` — Generated December predictions and chart.
- `validation_predictions.csv` — Final submission predictions.
- `docs/` — Technical report.

## Environment Setup

The solution was developed and tested using Python 3.12 in a Conda environment.

Clone the repository and navigate to the project root.

Create and activate the environment:

```bash
conda create -n spotter-ml python=3.12 -y
conda activate spotter-ml
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the installed dependencies:

```bash
python -m pip check
```

A complete dependency snapshot is available in `requirements-lock.txt` for reference.

## Data Preparation

Create a `data/` directory in the project root and place the original assessment files inside it:

```
data/
├── train_test.csv
├── validation.csv
├── validation_predictions_template.csv
└── december_chart_inputs.csv
```

Place the official `score.py` supplied with the assessment in the project root.

The original input datasets are preserved without modification.

## Training and Prediction

Execute the standalone training and inference script from the project root:

```bash
python train_predict.py
```

The script automatically:

- Loads and validates the labeled development dataset.
- Fits preprocessing and feature engineering transformations.
- Trains the three selected regression models on all 48,000 labeled shipments.
- Performs city-aware inference for all 12,000 official validation shipments.
- Generates predictions for all 31 December inputs.
- Validates prediction values and shipment identifiers.
- Saves the completed prediction files.

No notebook execution or pretrained model files are required to generate the final predictions.

### Generated Files

| File | Description |
|---|---|
| `validation_predictions.csv` | Final predictions for 12,000 shipments |
| `scorer_results/december_chart_inputs.csv` | Completed December predictions |

The completed December prediction file is saved separately to preserve the original input file.

## Official Output Validation

Run the official scoring script:

```bash
python score.py --predictions validation_predictions.csv --december-predictions scorer_results/december_chart_inputs.csv
```

The script validates both prediction files and generates:

```
scorer_results/candidate_december.png
```

Both prediction files successfully passed the official output validation checks during development.

## Reproducing the Experiments

Register the Conda environment as a notebook kernel:

```bash
python -m ipykernel install --user --name spotter-ml --display-name "Python (spotter-ml)"
```

Open the notebooks using VS Code or another compatible Jupyter interface, select the registered kernel, and execute them in numerical order from the `notebooks/` directory.

| Notebook | Description |
|---|---|
| `01_data_exploration.ipynb` | Exploratory analysis and data-quality assessment |
| `02_data_preprocessing.ipynb` | Data cleaning and preprocessing verification |
| `03_baseline_modeling.ipynb` | Baseline regression and residual analysis |
| `04_feature_engineering.ipynb` | Feature ablation and target representation experiments |
| `05_advanced_modeling.ipynb` | Advanced models, cold-start experiments, ensemble selection and verification |

## Reproducibility

The final training and inference pipeline was executed twice in the same software and hardware environment. Both runs independently trained the selected models and generated the complete prediction files.

SHA-256 hash comparisons confirmed byte-for-byte identical outputs.

**Validation predictions:**

```
14e0781e46e2092b749b84d794e66463f8e3215a38c2f696dfcb1cca3a4ba425
```

**December predictions:**

```
51a93eaa9e338fc15b17a796b086346f3a378d8730e121fc7e55ff8fddec8389
```

The complete training and inference workflow required approximately 6.6–6.8 seconds on the local Intel Core i5-12400 CPU.

Exact output reproducibility has been verified within the tested environment. Numerical differences may occur across different software versions or computing platforms.

## Limitations

- Extreme freight-rate observations remain challenging to predict and contribute substantially to RMSE.
- The available historical data does not cover multiple annual cycles, limiting the evaluation of annual seasonality.
- December forecasts capture weekly temporal variation but do not explicitly model holidays or changing market conditions.
- Unseen-city experiments simulate geographical generalization but cannot fully represent the official validation distribution.
- Repeated use of internal evaluation windows during model development may introduce model-selection bias.

## Submission

The assessment deliverables consist of:

- Reproducible solution code and execution instructions.
- Final validation prediction CSV.
- Technical report containing the validation methodology, experimental results, and official December prediction chart.
- Video walkthrough of the solution.

The supplied assessment materials and generated predictions are maintained separately from the source code repository.