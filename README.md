# Devixo Task 02 — Build and Compare Machine Learning Models

**Student:** Shahlal Jaffir  
**Dataset:** Kaggle — [Personal Key Indicators of Heart Disease](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease)  
**Target:** `HadHeartAttack` (Yes/No)

## Project status

This repository contains the reproducible Task 02 pipeline. Run the current pipeline to generate the dataset audit, model metrics, measured training times, classification reports, confusion matrices, qualitative model comparison, Random Forest GridSearchCV results, and HTML results page. No performance numbers are hard-coded or fabricated; results are calculated from the downloaded dataset when the pipeline runs.

## Dataset and provenance

The project uses Kamil Pytlak's public Kaggle dataset, which is based on CDC Behavioral Risk Factor Surveillance System survey data. The dataset's Kaggle page describes 400k+ adult records and a CC0 public-domain license. The 2022 version is used, preferring `heart_2022_with_nans.csv` so missing-value handling can be demonstrated. The target is `HadHeartAttack`.

This is a self-reported survey indicator, not a clinical diagnosis. Results must not be interpreted as medical advice or a clinical prediction system.

## Models

- Linear Regression (baseline; continuous predictions thresholded at 0.5)
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Linear Support Vector Machine

XGBoost is optional in the assignment and is not required for this baseline comparison.

## Preprocessing

1. Load the Kaggle dataset using KaggleHub.
2. Remove rows with missing/invalid target labels.
3. Remove exact duplicate rows before splitting.
4. Impute missing numerical values with the median and categorical values with the most frequent value.
5. Standardize numerical features and one-hot encode categorical features in a scikit-learn `ColumnTransformer` pipeline.
6. Use a stratified 80/20 train/test split with a fixed random seed.

The full cleaned dataset is audited. A reproducible stratified sample of up to 12,000 records is used for model fitting to keep SVM and KNN practical in a Colab runtime. The sample size is reported in the generated audit; no synthetic records are created.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Open the notebook `notebooks/Task_02_ML_Comparison.ipynb` from this repository, or clone the repository in a new notebook.
3. Run all cells. KaggleHub downloads the public dataset.
4. Wait for all six models and plots to finish.
5. Run the final notebook cell to generate `Task_02_Submission_Report.pdf` and download the complete results bundle. The bundle includes `dataset_audit.json`, `model_comparison.csv`, `classification_reports.txt`, `task02_results.html`, the PDF report, and all confusion-matrix PNGs.

## Local setup

```bash
python -m pip install -r requirements.txt
python model_pipeline.py
```

## Generated outputs

- `reports/dataset_audit.json`: row counts, duplicates, missingness, class counts, sample and split sizes.
- `reports/model_comparison.csv`: measured training time, accuracy, precision, recall and F1-score.
- `reports/model_qualitative_comparison.csv`: advantages and limitations for all six model variants.
- `reports/grid_search_results.json`: best Random Forest parameters, cross-validation F1, held-out test metrics, and tuning time.
- `reports/classification_reports.txt`: per-class classification reports.
- `reports/*_confusion_matrix.png`: confusion matrices for each model.
- `reports/task02_results.html`: automatically generated results page with metrics, training times, qualitative comparison, and GridSearchCV results.
- `reports/Task_02_Submission_Report.pdf`: generated PDF report (created by `generate_report.py` after the model run), including training-time comparison, advantages/limitations, and the tuning summary.
- `reports/task02_submission_bundle.zip` or the Colab-downloaded `Task_02_Submission_Bundle.zip`: packaged outputs.
- `reports/*_pipeline.joblib`: fitted preprocessing/model pipelines.

## Model comparison and hyperparameter tuning

The six required model variants are evaluated on the same stratified held-out test set. Training time is measured around each pipeline's `fit()` call on the current runtime, so it will vary with hardware and package versions. The comparison CSV and report include accuracy, precision, recall, F1-score, training time, plus qualitative advantages and limitations. A 3-fold `GridSearchCV` tunes a small Random Forest parameter grid using only the training split; the held-out test set is used only for the final tuned-model evaluation. The tuning output is saved in `reports/grid_search_results.json`.

## Reproducibility

Random seed: `42`. The held-out test set is stratified. Preprocessing is fitted within each model pipeline using training data only, preventing test-set leakage. The hyperparameter search also uses only training data for cross-validation.

## Important assignment note

The assignment brief lists "Linear Regression (Baseline)" alongside classifiers. Since Linear Regression is a regressor, this repository implements it literally as a baseline and converts its continuous output to binary predictions at threshold 0.5. The other five models are classifiers. This methodological choice is explicitly disclosed.

## License and attribution

Dataset: Kamil Pytlak, *Personal Key Indicators of Heart Disease*, Kaggle, CC0 public domain. The underlying data are derived from CDC BRFSS survey responses. Dataset use and attribution details are available on the [Kaggle dataset page](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease).
