# Task 02 requirement checklist

This document maps the Devixo Solutions assignment brief to the repository implementation.

| Assignment requirement | Implementation |
|---|---|
| Kaggle dataset with at least 1,000 records | KaggleHub downloads the Personal Key Indicators of Heart Disease 2022 dataset; the pipeline checks that more than 1,000 usable unique rows remain. |
| Load dataset | `model_pipeline.py` — `download_dataset()` and `load_and_audit()`. |
| Handle missing values | Median imputation for numeric columns; most-frequent imputation for categorical columns. |
| Remove duplicates | Exact duplicate rows are removed before the train/test split. |
| Encode categorical features | `OneHotEncoder(handle_unknown="ignore")`. |
| Scale numerical features | `StandardScaler` in the numeric preprocessing pipeline. |
| Training/testing split | Stratified 80/20 split with random seed 42. A reproducible stratified sample of up to 12,000 rows is used for model fitting to keep KNN/SVM practical; the full cleaned row count is retained in the audit. |
| At least three ML algorithms | Six model variants: Linear Regression baseline, Logistic Regression, Decision Tree, Random Forest, KNN, and linear SVM. |
| Classification metrics | Accuracy, positive-class precision, recall, F1-score, classification reports, and confusion matrices. |
| Model comparison table | `reports/model_comparison.csv` includes measured training time and evaluation metrics. |
| Advantages and limitations | `reports/model_qualitative_comparison.csv`, also included in the generated HTML and PDF reports. |
| Conclusion / model recommendation | Generated report identifies the highest-F1 model and provides the metrics needed to interpret the precision/recall trade-off. |
| Bonus: hyperparameter tuning | Three-fold `GridSearchCV` for Random Forest; best parameters, cross-validation F1, held-out test metrics, and tuning time are saved to `reports/grid_search_results.json`. |

## Important interpretation notes

- The target `HadHeartAttack` is a self-reported survey indicator, not a medical diagnosis.
- The Linear Regression entry is explicitly a baseline regressor thresholded at 0.5 for binary comparison; it is not a standard classification algorithm.
- Training times are measured at execution and vary by runtime hardware and package versions. They are not hard-coded.
- Grid search uses the training split only. The held-out test set is reserved for final evaluation.
- The generated report and outputs are only current after the notebook or `model_pipeline.py` has been run successfully with the dataset.

## Run

```bash
python -m pip install -r requirements.txt
python model_pipeline.py
python generate_report.py
```

For Google Colab, use `notebooks/Task_02_ML_Comparison.ipynb`.
