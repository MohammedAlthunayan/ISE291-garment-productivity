# Garment Team Productivity Analysis

Project for **ISE 291: Introduction to Data Science** (Term 261, KFUPM). This repository is my copy of a three-person team project. My part was the review and comparison of OLS, Ridge and Lasso, model evaluation, and interpretation of the results.

## Objectives

- Study why recorded productivity varies between garment teams.
- Test whether operating conditions help predict `actual_productivity`, treated as a continuous value.
- Compare three linear regression methods: OLS, Ridge and Lasso.

Some inputs, such as overtime and idle time, are only known during or after a shift. The model therefore estimates productivity when those values are known. It is not a verified before-shift forecast.

## Data

[Productivity Prediction of Garment Employees](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees), UCI Machine Learning Repository, DOI [10.24432/C51S6D](https://doi.org/10.24432/C51S6D), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The raw file has 1,197 team-day records and 15 columns. We use 12 inputs:

- **Numerical (8):** targeted productivity, SMV (allocated task time), work in progress (WIP), overtime, idle time, idle workers, style changes, number of workers.
- **Categorical (4):** quarter (part of the month), department, weekday, team.

`date` is kept only for checking records. `incentive` is left out because we could not confirm whether it is decided before or after productivity is measured.

## Methodology

1. **Cleaning.** Fixed department labels (`sweing` to `sewing`, extra spaces removed). Kept the 37 productivity values above 1 and flagged them, since their validity is unclear.
2. **Split.** 60% training, 20% validation, 20% test (random seed 291).
3. **Outliers.** Applied 1.5 × IQR limits computed from the training data, and removed flagged rows from fitting only (57 rows, leaving 661). Validation (239) and test (240) keep all their rows.
4. **Missing values.** All 506 missing WIP values belong to the finishing department. They are filled with the training mean as a placeholder, not a recovered inventory figure.
5. **Encoding and scaling.** Dummy variables for categories (29 encoded inputs), then standardization using training statistics.
6. **Modeling.** OLS, plus Ridge and Lasso with alpha in {0.001, 0.01, 0.1, 1, 10, 100, 1000}. The model with the lowest validation mean squared error (MSE) was selected, then scored on the test set.

## Key findings

**Exploration** (cleaned training data)

- Mean productivity is 0.749 and the median is 0.800.
- Targeted productivity has the strongest numerical correlation with actual productivity (r = 0.40).
- SMV and number of workers are strongly correlated (r = 0.91).
- Department means are almost equal (finishing 0.751, sewing 0.747), but the medians differ (0.808 and 0.751).

**Model comparison** (best setting of each method)

| Model | Training MSE | Validation MSE |
|---|---|---|
| OLS | 0.017729 | **0.022048** |
| Ridge (alpha = 0.001) | 0.017729 | 0.022048 |
| Lasso (alpha = 0.001) | 0.017861 | 0.022705 |
| Predicting the training mean | n/a | 0.028532 |

OLS ranks first, but its lead over Ridge is too small to matter in practice. Lasso set 4 of the 29 coefficients to zero.

**Test results for the selected model (OLS)**

| Evaluation | Rows | MSE |
|---|---|---|
| OLS | 240 | 0.028849 |
| Predicting the training mean | 240 | 0.034008 |

OLS reduces test MSE by about **15.17%** compared with predicting the mean. Error is much higher on the 26 test rows with unusual inputs (MSE 0.0679) than on the other 214 (MSE 0.0241), so the model should not be used to extrapolate to extreme conditions.

## Limitations

- The same teams and dates appear across the random splits, and the data covers a short period, so the results do not show performance on future months or at another factory.
- The test data was already used in an earlier version of the analysis, so new records are needed to confirm the result.
- The relationships are associations. They do not show that changing targets or staffing would change productivity.
- Team-level estimates should not be used to penalize individual workers.

## Files

| File | Description |
|---|---|
| [ISE291_Model.ipynb](ISE291_Model.ipynb) | Full analysis: data quality, preparation, exploration, models and results |
| [garments_worker_productivity.csv](garments_worker_productivity.csv) | Raw dataset from UCI |
| [garments_cleaned.csv](garments_cleaned.csv) | Cleaned export (1,096 rows) produced by the notebook |

## How to run

```
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook ISE291_Model.ipynb
```

Run all cells from the top, with the raw CSV in the same folder. The notebook rewrites `garments_cleaned.csv`.
