# Machine Learning: Socioeconomic Factors Associated With Various Chronic Health Conditions

## 1. Research Question & Methodology

### Research Question
> **Which state-level demographic, socioeconomic, and healthcare factors are associated with higher chronic disease rates?**

The overall analysis completed focuses on **chronic disease prevelance** across the 50 U.S. states.

#### test



This analysis focuses on **adult diabetes prevalence** across the 50 U.S. states.

### Method Selection
Linear regression (`pyspark.ml.regression.LinearRegression`). Cross-validation chooses between OLS, ridge, lasso and elastic net regularization.

### Target Variable
**Adult diabetes prevalence (%)**: CDI question *"Diabetes among adults"*, Crude Prevalence, Overall stratification, averaged per state (the CDI reports it for 2019–2020). The target is built the same way as in the team template (`ml/lin_reg_template.ipynb`).

The `diabetes_pct` column in `merged_state_health.csv` was not used. It averages every Diabetes question, including gestational diabetes, and has only a 0.78 correlation with adult diabetes prevalence.

### Feature Selection
Features come from the cleaned ACS and SAHIE data in `merged_dataset/merged_state_health.csv`. All features are standardized, so the coefficients can be compared with each other.

| Feature set | Features | Reason |
|---|---|---|
| `reduced_5` | poverty %, unemployment %, uninsured %, crowded housing %, avg commute | Drops the wealth features that are strongly correlated with poverty (\|r\| > 0.7) |
| `acs_10` | all 10 ACS features: median household income, poverty %, unemployment %, income $150k+ %, avg commute, commute 60+ min %, crowded housing %, housing cost burden %, service jobs %, management/professional jobs % | Full socioeconomic set from the ACS EDA, the same as the team template |
| `acs_10_uninsured_smoking` | `acs_10` + uninsured % + smoking % | Tests whether insurance coverage and smoking add information |

### Justification
- The target is continuous, so regression fits.
- The coefficients show which factors matter and in which direction, which is what the research question asks.
- With only 50 observations, simple linear models are less likely to overfit.
- Several ACS features are highly correlated (up to |r| = 0.96). Lasso and ridge stabilize the coefficients, and lasso drops redundant features.

## 2. Implementation & Evaluation

**Script:** [`scripts/ml_diabetes_regression.py`](../scripts/ml_diabetes_regression.py)

### How to Run

**Input files**
- `chronic_2016_2020.csv`: the CDI data (unzip `data/chronic_2016_2020.zip`)
- `merged_state_health.csv`: from `merged_dataset/`

**On Databricks (serverless)**
1. Upload both CSV files to a Unity Catalog Volume, e.g. `/Volumes/workspace/default/health_data_cs483/`.
2. Create a notebook and paste in the script.
3. Set the paths at the top of the script:
   ```python
   CDI_ZIP = ""
   CDI_CSV = "/Volumes/workspace/default/health_data_cs483/chronic_2016_2020.csv"
   FEATURES_CSV = "/Volumes/workspace/default/health_data_cs483/merged_state_health.csv"
   OUT_DIR = "/Volumes/workspace/default/health_data_cs483/ml_diabetes"
   ```
4. Add these lines after the imports. Serverless Spark ML needs a Volume folder for temporary data.
   ```python
   os.environ["SPARKML_TEMP_DFS_PATH"] = "/Volumes/workspace/default/health_data_cs483/tmp"
   os.makedirs("/Volumes/workspace/default/health_data_cs483/tmp", exist_ok=True)
   ```
5. Delete the last line, `spark.stop()`, and run the notebook. The plots and CSVs are saved to `OUT_DIR`.

**Locally**
- Requires Python 3, Java 17, and `pip install pyspark pandas matplotlib`.
- From the repo root, run `python scripts/ml_diabetes_regression.py`. The CDI zip is extracted automatically, and the output is saved to `ml_diabetes/`.

### Experimental Setup
| Step | Details |
|---|---|
| Pipeline | `VectorAssembler → StandardScaler → LinearRegression` |
| Tuning | `CrossValidator`, 5 folds, `parallelism=4`, `regParam ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}` × `elasticNetParam ∈ {0, 0.5, 1}`, selected by RMSE |
| Evaluation | 5-fold out-of-fold predictions: each state is predicted by a model trained without it |
| Baseline | Predicts the training-fold mean |
| Metrics | RMSE, MAE, R² (`RegressionEvaluator`) |
| Interpretation | Coefficients from the tuned model refit on all states; p-values from an OLS fit |

Cross-validation is used instead of a single train/test split because a 20% test set would contain only about 10 states.

### Results

| Feature set | Best regularization | CV RMSE | CV MAE | CV R² | Train R² |
|---|---|---|---|---|---|
| Baseline (mean) | – | 1.991 | – | 0.000 | – |
| `reduced_5` | OLS | 1.146 | 0.909 | 0.649 | 0.734 |
| **`acs_10`** | **Lasso (`regParam = 0.05`)** | **0.989** | **0.807** | **0.739** | 0.830 |
| `acs_10_uninsured_smoking` | Lasso (`regParam = 0.05`) | 1.028 | 0.809 | 0.718 | 0.829 |

The best model explains about 74% of the variation in adult diabetes rates between states it was not trained on, and its error is half the baseline's.

### Coefficients of the Best Model (`acs_10`)

| Feature | Standardized coefficient | OLS p-value |
|---|---|---|
| Avg commute time | **+1.04** | **0.0005** |
| Poverty % | +0.89 | 0.21 |
| Unemployment % | +0.06 | 0.98 |
| Crowded housing % | −0.06 | 0.69 |
| Service jobs % | −0.10 | 0.45 |
| Housing cost burden % | **−0.51** | **0.010** |
| Management/professional jobs % | **−0.73** | **0.0015** |
| Median household income | 0 (dropped by lasso) | 0.24 |
| Income $150k+ % | 0 (dropped by lasso) | 0.08 |
| Commute 60+ min % | 0 (dropped by lasso) | 0.16 |

Correlations with adult diabetes prevalence: poverty +0.80, median income −0.64, smoking +0.61, management/professional jobs −0.60, unemployment +0.52.

## 3. Visualizations

![Coefficients](./coefficients.png)

![Predicted vs actual](./predicted_vs_actual.png)

![Residuals](./residuals.png)

![Model comparison](./model_comparison.png)

## 4. Spark Execution DAGs

The pipeline ran on Databricks serverless compute.

**Data read and join:** scan of the CDI CSV, filter, aggregation by state, and inner join with the features.
![DAG: data read and join](./DAG_L110_Data_Read_and_Join.png)

**Cross-validation folds:** five parallel scans, one per fold, combined into the out-of-fold predictions.
![DAG: 5 CV folds](./DAG_L159_CrossValidation_5_Folds.png)

**Model training data:** the CrossValidator's random split that builds a fold's training set.
![DAG: model training data](./DAG_L1401_Model_Training_Data.png)

## 5. Conclusions

1. **Socioeconomic conditions strongly predict adult diabetes rates.** The model explains about 74% of the variation between states on held-out data.
2. **Poverty is the strongest single factor** (r = 0.80). Its p-value in the full model is not significant only because it overlaps with the income and occupation features.
3. **Longer average commutes** are associated with higher diabetes rates (p < 0.001).
4. **More management/professional jobs** are associated with lower diabetes rates (p = 0.002).
5. **Housing cost burden** has a negative coefficient. This most likely reflects wealthier, high-cost states rather than a direct effect.
6. **Insurance coverage and smoking add no predictive value** once socioeconomic factors are included.

### Limitations
- Only 50 observations, so the metrics vary slightly with how the folds are split.
- The results are state-level associations, not causal effects.
- The target covers 2019–2020, while the ACS features are 2016–2020 estimates.

## 6. Team Contribution

| Member | Target variable | Report |
|---|---|---|
| Elda Shatro | _TODO_ | _TODO_ |
| Advait Mallela | _TODO_ | _TODO_ |
| Aashika Lilaramani | _TODO_ | _TODO_ |
| Saifullah Shakeel | _TODO_ | _TODO_ |
