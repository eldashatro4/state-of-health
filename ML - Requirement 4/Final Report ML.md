# Machine Learning Final Report: Socioeconomic, Demographic, and Healthcare Factors Associated With Various Chronic Health Conditions

# Diabetes Prevalence

## 1. Research Question & Methodology

### Research Question
> **Which state-level demographic, socioeconomic, and healthcare factors are associated with diabetes rates?**

This analysis focuses on **adult diabetes prevalence** across the 50 U.S. states.

### Method Selection
Linear regression (`pyspark.ml.regression.LinearRegression`). Cross-validation chooses between OLS, ridge, lasso and elastic net regularization.

**Adult diabetes prevalence (%)**: CDI question *"Diabetes among adults"*, Crude Prevalence, Overall stratification, averaged per state (the CDI reports it for 2019–2020). The target is built the same way as in the team template (`ml/lin_reg_template.ipynb`).

The `diabetes_pct` column in `merged_state_health.csv` was not used. It averages every Diabetes question, including gestational diabetes, and has only a 0.78 correlation with adult diabetes prevalence.

### Feature Selection and Justification
Features come from the cleaned ACS and SAHIE data in `merged_dataset/merged_state_health.csv`. All features are standardized, so the coefficients can be compared with each other.

| Feature set | Features | Reason |
|---|---|---|
| `reduced_5` | poverty %, unemployment %, uninsured %, crowded housing %, avg commute | Drops the wealth features that are strongly correlated with poverty (\|r\| > 0.7) |
| `acs_10` | all 10 ACS features: median household income, poverty %, unemployment %, income $150k+ %, avg commute, commute 60+ min %, crowded housing %, housing cost burden %, service jobs %, management/professional jobs % | Full socioeconomic set from the ACS EDA, the same as the team template |
| `acs_10_uninsured_smoking` | `acs_10` + uninsured % + smoking % | Tests whether insurance coverage and smoking add information |

- The target is continuous, so regression fits.
- The coefficients show which factors matter and in which direction, which is what the research question asks.
- With only 50 observations, simple linear models are less likely to overfit.
- Several ACS features are highly correlated (up to |r| = 0.96). Lasso and ridge stabilize the coefficients, and lasso drops redundant features.

## 2. Implementation & Evaluation

**Script:** [`scripts/ML/ml_diabetes_regression.py`](../scripts/ML/ml_diabetes_regression.py)

### How to Run

**Input files**
- `chronic_2016_2020.csv`: the CDI data (unzip `data/chronic_2016_2020.zip`)
- `merged_state_health.csv`: from `data/merged_dataset/`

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
- From the repo root, run `python scripts/ML/ml_diabetes_regression.py`. The CDI zip is extracted automatically, and the output is saved to `ml_diabetes/`.

### Experimental Setup and Results
| Step | Details |
|---|---|
| Pipeline | `VectorAssembler → StandardScaler → LinearRegression` |
| Tuning | `CrossValidator`, 5 folds, `parallelism=4`, `regParam ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5}` × `elasticNetParam ∈ {0, 0.5, 1}`, selected by RMSE |
| Evaluation | 5-fold out-of-fold predictions: each state is predicted by a model trained without it |
| Baseline | Predicts the training-fold mean |
| Metrics | RMSE, MAE, R² (`RegressionEvaluator`) |
| Interpretation | Coefficients from the tuned model refit on all states; p-values from an OLS fit |


| Feature set | Best regularization | CV RMSE | CV MAE | CV R² | Train R² |
|---|---|---|---|---|---|
| Baseline (mean) | – | 1.991 | – | 0.000 | – |
| `reduced_5` | OLS | 1.146 | 0.909 | 0.649 | 0.734 |
| **`acs_10`** | **Lasso (`regParam = 0.05`)** | **0.989** | **0.807** | **0.739** | 0.830 |
| `acs_10_uninsured_smoking` | Lasso (`regParam = 0.05`) | 1.028 | 0.809 | 0.718 | 0.829 |

The best model explains about 74% of the variation in adult diabetes rates between states it was not trained on, and its error is half the baseline's.

#### Coefficients of the Best Model (`acs_10`)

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

![Coefficients](./ml_diabetes/coefficients.png)

![Predicted vs actual](./ml_diabetes/predicted_vs_actual.png)

![Residuals](./ml_diabetes/residuals.png)

![Model comparison](./ml_diabetes/model_comparison.png)

## 4. Spark Execution DAGs

The pipeline ran on Databricks serverless compute.

**Data read and join:** scan of the CDI CSV, filter, aggregation by state, and inner join with the features.
![DAG: data read and join](./ml_diabetes/DAG_L110_Data_Read_and_Join.png)

**Cross-validation folds:** five parallel scans, one per fold, combined into the out-of-fold predictions.
![DAG: 5 CV folds](./ml_diabetes/DAG_L159_CrossValidation_5_Folds.png)

**Model training data:** the CrossValidator's random split that builds a fold's training set.
![DAG: model training data](./ml_diabetes/DAG_L1401_Model_Training_Data.png)

## 5. Conclusions

1. **Socioeconomic conditions strongly predict adult diabetes rates.** The model explains about 74% of the variation between states on held-out data.
2. **Poverty is the strongest single factor** (r = 0.80). Its p-value in the full model is not significant only because it overlaps with the income and occupation features.
3. **Longer average commutes** are associated with higher diabetes rates (p < 0.001).
4. **More management/professional jobs** are associated with lower diabetes rates (p = 0.002).
5. **Housing cost burden** has a negative coefficient. This most likely reflects wealthier, high-cost states rather than a direct effect.
6. **Insurance coverage and smoking add no predictive value** once socioeconomic factors are included.

<!-- #### Limitations
- Only 50 observations, so the metrics vary slightly with how the folds are split.
- The results are state-level associations, not causal effects.
- The target covers 2019–2020, while the ACS features are 2016–2020 estimates. -->

# Short Sleep Durations

## 1. Research Question & Methodology

### Research Question
> **Which state-level socioeconomic, employment and commuting factors are associated with shorter sleep duration among adults?**

This analysis focuses on **adult short sleep duration prevelance** across the 50 U.S. states.

### Method Selection
Linear regression (pyspark.ml.regression.LinearRegression) using ordinary least squares (OLS) without regularization.

Adult short sleep duration prevalence (%): CDI question "Short sleep duration among adults", Crude Prevalence, Overall stratification, extracted from the Sleep_Overall_Overall column and averaged across available years for each state.

The target variable, sleep_rate, is calculated from the cleaned CDI dataset and joined with the socioeconomic features from merged_state_health.csv using state names.

### Feature Selection and Justification
Features come from the cleaned socioeconomic data in merged_state_health.csv. Four features were selected to examine how income, commuting, and occupation are associated with short sleep duration.

| Feature | Justification |
|---|---|
| median_household_income | Examines whether household income is associated with short sleep duration |
| avg_commute_min | Tests whether longer commutes are associated with reduced time available for sleep |
| service_jobs_pct | Examines whether service occupations, which may involve irregular work schedules, are associated with short sleep duration |
| mgmt_prof_jobs_pct | Examines whether management and professional occupations are associated with differences in sleep duration |

- The target is continuous, so regression fits.
- The coefficients show the direction of the relationship between each feature and short sleep duration.
- With a small state-level dataset, a simple linear model with four features limits model complexity.
- T-values and p-values help identify which features have statistically significant associations.
- Features are not standardized. Absolute t-statistics are used to compare the strength of statistical evidence across features.

## 2. Implementation & Evaluation

**Script:** [`scripts/ML/lin_reg_sleep.py`](../scripts/ML/lin_reg_sleep.py)

### How to Run

**Input files**
- cleaned_base_cdi: the cleaned CDI dataset in Parquet format.
- merged_state_health.csv: the merged state-level socioeconomic and health dataset.

**On Databricks (serverless)**
1. Upload the cleaned CDI Parquet dataset and merged CSV file to a Unity Catalog Volume, e.g. /Volumes/workspace/default/health_data_volume/.
2. Create a Python notebook and paste or import the script.
3. Set the paths at the top of the script:
- base_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
- merge_path = "/Volumes/workspace/default/health_data_volume/merged_state_health.csv"
4. Verify that the Parquet read paths match the uploaded directory structure.
5. Run the notebook to filter the CDI data, aggregate short sleep duration prevalence by state, join the socioeconomic features, and train the linear regression model.
6. View the printed t-values, p-values, and model intercept.

**Locally**
- Requires Python 3, a compatible Java installation, and pip install pyspark.
- Initialize a local SparkSession, replace the Databricks Volume paths with local dataset paths, and replace Databricks-specific display() calls with .show().
- Run python scripts/ML/lin_reg_sleep.py from the repository root after making these changes.

### Experimental Setup and Results
The CDI data is filtered to include crude prevalence of short sleep duration among adults and averaged across available years for each state. The aggregated data is combined with the selected socioeconomic features using a left join on state names. Feature columns containing missing values and rows with missing target values are removed before training. A VectorAssembler combines the selected features into a single feature vector, which is passed into a linear regression model with an intercept and no regularization (regParam = 0.0, elasticNetParam = 0.0). The model is trained on the full cleaned dataset, and t-values and p-values are used to evaluate the direction and statistical significance of each feature. A significance level of 0.05 is used to identify statistically significant associations.

| Feature | T-value | P-value |
|---|---|---|
| Median household income | +1.9697 | 0.055052 |
| Average commute time | +1.9697 | < 0.000001 |
| Service jobs % | +1.9697 | 0.116840 |
| Management/professional jobs % | +1.9697 | < 0.000001 |

**Model intercept:** 51.0763

Average commute time and management/professional jobs are the two statistically significant features. Average commute time has the highest absolute t-statistic and is positively associated with short sleep duration, while management/professional jobs have a negative association.

Median household income is close to the significance threshold but is not statistically significant at the 0.05 level. Service jobs also do not have a statistically significant association with short sleep duration.

## 3. Visualizations

![Feature Importance](/ML%20-%20Requirement%204/ml_sleep_duration/lin_reg_sleep_feature_importance.png)
![Scatterplot](/ML%20-%20Requirement%204/ml_sleep_duration/lin_reg_sleep_scatterplot.png)
![Metrics](/ML%20-%20Requirement%204/ml_sleep_duration/lin_reg_sleep_tvalue_pvalue.png)

## 4. Spark Execution DAGs

The pipeline ran on Databricks serverless compute.

Data aggregation: The CDI Parquet data is filtered to include adult short sleep duration and crude prevalence. The observations are grouped by state, and the average short sleep duration prevalence is calculated.

![DAG_ML_aggregate](/ML%20-%20Requirement%204/ml_sleep_duration/DAG_ML_aggregate.png)

Data join: The aggregated state-level sleep duration data is combined with the socioeconomic features using a left join on state names.
![DAG_ML_join](/ML%20-%20Requirement%204/ml_sleep_duration/DAG_ML_join.png)

## 5. Conclusions
1. **Average commute time and management/professional jobs are significantly associated with adult short sleep duration.** Both features have p-values below 0.001 after accounting for the other features in the model.

2. **Longer average commutes are associated with higher short sleep duration prevalence (t = 6.47, p < 0.001).** Average commute time has the highest absolute t-statistic, suggesting the strongest statistical evidence of an association among the selected features. Longer commutes may leave adults with less time available for sleep.

3. **More management/professional jobs are associated with lower short sleep duration prevalence (t = −6.18, p < 0.001).** This may reflect differences in working conditions or schedules across occupations.

4. **Median household income has a positive but statistically insignificant association with short sleep duration (p = 0.055).** Although close to the significance threshold, there is insufficient evidence of an independent association at the 0.05 level.

5. **Service jobs are not statistically significant (p = 0.117).** The model does not provide sufficient evidence that the percentage of service occupations is independently associated with short sleep duration.

6. **Commuting and occupational composition have stronger statistical evidence of an association than household income in this model.** However, these state-level associations do not establish causation, and further evaluation is needed to assess predictive performance.

1. **Conclusion** Explanation

# Mentally Unhealthy Days

## 1. Research Question & Methodology

### Research Question
> **What are the contributing factors to the average mentally unhealthy days in adults across every state?**

### Method Selection
We decided to use linear regression and random forests, because they are both interpretable models that will allow us to understand which features explain the average mentally unhealthy days best. These models are also both implemented in Pyspark allowing for faster computation speeds on Databricks as opposed to models implemented in other libraries.

This approach is well suited to the research question, because both models are standard ways to perform statistical analysis on a dataset. Regression analysis, in particular, is an important method for deriving statistically accurate conclusions and for understanding the relationships between features and target variables.

### Feature Selection and Justification
After a few iterations with different combinations of features, I settled on using housing cost burden rate, overcrowded housing unit rate, unemployment rate, and management and professional jobs rate for linear regression. The random forest used management and professional jobs rate, poverty rate, unemployment rate, median household income, commute over an hour rate, and housing cost burden rate. Both of these feature sets were subsets of the merged feature dataset, and the specific features were chosen  based on what maximized the R^2 of a given model while still being statistically significant.

## 2. Implementation & Evaluation

**Script:** [`scripts/ML/lin_reg_advait.py`](../scripts/ML/lin_reg_advait.py)
**Script:** [`scripts/ML/rand_forest_advait.py`](../scripts/ML/rand_forest_advait.py)

### How to Run

**Input files**
- `cleaned_base_cdi.csv`: the CDI data (unzip `cleaned_base_cdi.zip`)
- `merged_state_health.csv`: from `data/merged_dataset/`

**On Databricks (serverless)**
1. Upload both files to a Unity Catalog Volume, e.g. `/Volumes/workspace/default/health_data_volume/`.
2. Create a notebook and paste in the script.
3. Set the paths at the top of the script:
   ```python
   base_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
   merge_path = "/Volumes/workspace/default/health_data_volume/merged_state_health.csv"
   ```
4. Run the notebook.

### Experimental Setup and Results
Both the linear regression model and the random forest were implemented using PySpark's native regression library. Because we were training models in order to do a statistical analysis of the dataset's most important features, we did not split the dataset. The metrics used to determine whether a feature was statistically significant in linear regression were the p-values generated from the model summary. If a p-value is <0.05, the feature is significant, whereas for the random forest, significance was determined with feature importance and feature importance rank.

The linear regression model had an R^2 of 0.6739, and the random forest had an R^2 of 0.7780. The results for each model based on the specified metric is showed in the below tables, with linear regression being the first table and random forest being the second:

| Feature | P-value |
| --- | --- |
| Housing Cost Burden % | 0.0372 |
| Overcrowded Housing Unit % | 0.0017 |
| Unemployment % | 0.0008 |
| Mgmt and Prof. Jobs % | 2.712e-07 |

| Feature | Feature Importance |
| --- | --- |
| Mgmt and Prof. Jobs % | 0.2543 |
| Poverty % | 0.2217 |
| Median Household Income | 0.2213 |
| Unemployment % | 0.1520 |
| 1+ Hour Commute % | 0.0969 |
| Housing Cost Burden % | 0.0539 |

Visualizations for both models are in the section below.

## 3. Visualizations

![Lin Reg 1](./ml_advait/lin_reg_p_val.png)
![Lin Reg 2](./ml_advait/lin_reg_pred_v_actual.png)
![Rand Forest](./ml_advait/rand_forest_importance.png)

## 4. Spark Execution DAGs

The pipeline ran on Databricks serverless compute.

Linear Regression DAG:
![Lin Reg DAG](./ml_advait/lin_reg_dag_advait.png)

Random Forest DAG:
![Random Forest DAG](./ml_advait/rand_forest_dag_advait.png)

## 5. Conclusions
In both models, management and professional jobs rate was the most significant feature, and this makes sense as having a job in such fields typically means a higher chance of having health insurance that covers mental health care. Having mental health care makes one more aware of and more willing to take measures for mentally unhealthy days. Economic features generally seemed to be more significant than housing features as unemployment rate was quite significant in linear regression and poverty rate was quite significant in the random tree. Further work to explain average mentally unhealthy days could be done by adding more features or using different models.

















# Smoking
## 1. Research Question & Methodology

### Research Question
> **Question**

This analysis focuses on **focus** across the 50 U.S. states.

### Method Selection


### Feature Selection and Justification

## 2. Implementation & Evaluation

**Script:** [`script`](script)

### How to Run

**Input files**
- 

**On Databricks (serverless)**
1. Upload both CSV files to a Unity Catalog Volume, e.g. `/Volumes/workspace/default/health_data_cs483/`.
2. 

**Locally**
- 

### Experimental Setup and Results
| Step | Details |
|---|---|


| Feature | Metric 1 | Metric 2 |
|---|---|---|


## 3. Visualizations

![visualization](visualization)

## 4. Spark Execution DAGs

The pipeline ran on Databricks serverless compute.

![DAG](dag)

## 5. Conclusions

1. **Conclusion** Explanation



















# Team Contribution

| Member | Target variable | Report |
|---|---|---|
| Elda Shatro | Diabetes | _TODO_ |
| Aashika Lilaramani | Short Sleep Durations | _TODO_ |
| Advait Mallela | Mentally Unhealthy Days | _TODO_ |
| Saifullah Shakeel | Smoking | _TODO_ |
