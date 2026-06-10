# Kaggle CEIP Data Science Competition

This repository contains baseline models, exploratory data analysis (EDA), and threshold optimization scripts for the CEIP Data Science Kaggle competition (MIT-WPU).

## Project Structure

* `research_eda.py`: Performs exploratory data analysis, checks for missing values, duplicate rows, and evaluates train/test distribution differences using adversarial validation.
* `baseline_models.py`: Trains and evaluates baseline models (LightGBM, XGBoost, CatBoost) using Stratified K-Fold cross-validation and generates out-of-fold (OOF) predictions.
* `optimize_threshold.py`: Optimizes the prediction threshold for the target metric (F1 score) based on the OOF predictions.
* `test_magic.py`: Additional experimentation script.

## Getting Started

### Prerequisites

* Python 3.x
* Required libraries: `pandas`, `numpy`, `lightgbm`, `xgboost`, `catboost`, `scikit-learn`

### Running the Code

1. Download the competition data (`train.parquet`, `test.parquet`) and place them in the root directory.
2. Run EDA: `python research_eda.py`
3. Train baseline models: `python baseline_models.py`
4. Optimize threshold: `python optimize_threshold.py`

## Note

The `.parquet` data files and `.npy` prediction files are ignored by git due to their size.
