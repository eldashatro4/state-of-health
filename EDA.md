# Exploratory Data Analysis & Data Cleaning: Summary Report

This report summarizes the team's EDA and data cleaning across all three data sources. Each data source has its own detailed report with full statistics, plots, and Spark DAGs:

| Data source | Detailed report | Code | Team member(s) |
|---|---|---|---|
| U.S. Chronic Disease Indicators (CDI), base dataset | [eda_base_dataset/EDA.md](EDA%20-%20Requirement%203/eda_base_dataset/EDA.md) | `eda_base_dataset/clean_base_dataset.ipynb`, `eda_advait.ipynb`, `eda_Saifullah.ipynb` | Advait Mallela, Saifullah Shakeel |
| American Community Survey (ACS) 2016–2020 | [eda_acs/EDA.md](EDA%20-%20Requirement%203/eda_acs/EDA.md) | `eda_acs/acs_eda.ipynb`, `eda_acs/clean_acs.py` | Elda Shatro |
| Small Area Health Insurance Estimates (SAHIE) | [eda_sahie/EDA_SAHIE.md](EDA%20-%20Requirement%203/eda_sahie/EDA_SAHIE.md) | `eda_sahie/health_data_EDA.ipynb` | Aashika Lilaramani |

All paths above are relative to `EDA - Requirement 3/`. Python exports of the notebooks are also in `scripts/EDA/`.

## Methodology

All EDA and cleaning code was run with Apache Spark (PySpark) on Databricks serverless compute. The raw files were uploaded to a Unity Catalog Volume and read into Spark DataFrames. For each data source we:

1. **Ran diagnostic checks:** missing values, duplicate records, inconsistent formatting (extra whitespace, filler values such as "NA"), and data types (casting numeric columns and checking for values that failed to cast). Feature scaling is covered in the ACS report, where the features are standardized into z-scores.
2. **Selected a subset of features:** each dataset has many columns, so we chose the features most relevant to the research question: *Which state-level demographic, socioeconomic, and healthcare factors are associated with higher chronic disease rates?*
3. **Computed descriptive statistics:** mean, standard deviation, min/max, and quartiles for each selected feature.
4. **Visualized the features:** histograms, box plots, scatter plots, and correlation heatmaps.
5. **Checked for outliers:** we used the 1.5 × IQR rule for all three datasets, plus z-scores for the ACS data.
6. **Cleaned the data and saved it** in a form that can be merged by state.

## Data Sources at a Glance

| | CDI (base) | ACS | SAHIE |
|---|---|---|---|
| Format | JSON / CSV | CSV | CSV |
| Raw size | ~400K rows | 52 rows × 144 columns | ~1.6M rows |
| Granularity | State × year × indicator × stratification | State (5-year estimate) | State and county × year × demographic group |
| Features explored | Dental visits, smoking, asthma, alcohol, diabetes, mental health, immunization (%) | 10 socioeconomic features (income, poverty, unemployment, commuting, housing, occupation) | NIC (number insured), NUI (number uninsured) |
| Issues found | Nulls in `DataValue`; duplicate rows | None (already clean); Puerto Rico and map columns removed | Highly skewed population counts |
| Outlier decision | Retained | Retained | Retained |

## Key Findings

### CDI (base dataset)
- The only column with nulls was `DataValue`. Those rows and all duplicate rows were dropped, and `DataValue` was cast to numeric. The data was then pivoted so each topic and stratification became its own column.
- The 1.5 × IQR rule flagged only a few states: Utah (low) and Wisconsin (high) for alcohol, and Colorado, Utah, and Wyoming (low) for diabetes. We kept them because with only 50 states, extreme values carry real signal.
- Smoking is negatively related to dental visits, but shows almost no relationship with asthma. Pairwise relationships between chronic conditions and preventive behaviors were weak (R² from 0.017 to 0.066), which suggests confounders such as income and insurance. This motivated bringing in the ACS and SAHIE data.

![Base dataset box plots](EDA%20-%20Requirement%203/eda_base_dataset/project_boxplot.png)
![Smoking vs dental visits](EDA%20-%20Requirement%203/eda_base_dataset/project_smokers_dentists.png)

### ACS
- No missing values, duplicates, formatting problems, or invalid percentages were found. We removed Puerto Rico (to match 50 states + DC) and the map/ID columns, and renamed the census codes to readable names.
- Most features are right-skewed, and they are on very different scales (dollars vs. percentages), so they were standardized into z-scores before modeling.
- IQR and z-score checks flagged states such as DC (professional jobs, high income), NY/NJ/MD (long commutes), HI/CA/AK (crowded housing), and NV (service jobs). All have real-world explanations, so they were kept.
- Income, % earning $150K+, and % professional jobs are highly correlated (r = 0.80–0.96), and income and poverty are strongly negatively correlated (r = −0.72). This overlap motivated regularized regression and PCA in the ML stage.

![ACS histograms](EDA%20-%20Requirement%203/eda_acs/acs_histograms.png)
![ACS correlation heatmap](EDA%20-%20Requirement%203/eda_acs/acs_correlation.png)

### SAHIE
- NIC and NUI are population counts that vary by orders of magnitude across states, counties, and demographic groups. A log transformation was used for visualization only.
- The IQR rule flagged 233,055 NIC and 230,414 NUI values as outliers. These reflect real population-size differences, so no values were removed or capped.
- The data was filtered to the overall demographic categories and aggregated to one row per state and year so it can be merged with the other sources.

![SAHIE NIC distribution](EDA%20-%20Requirement%203/eda_sahie/log_dist_NIC.png)
![SAHIE NIC vs NUI](EDA%20-%20Requirement%203/eda_sahie/log_NIC_vs_NUI.png)

## Data Integration

The three cleaned datasets are merged with Spark in `scripts/EDA/merge_datasets.py` and joined on state name. Each source is first reduced to one row per state: the CDI indicators are averaged over 2016–2020, SAHIE is converted to an uninsured rate (NUI / (NIC + NUI)) and averaged over 2016–2020, and the 10 selected ACS features are used. DC is dropped by the inner join because the base dataset excludes it. The output, `data/merged_dataset/merged_state_health.csv`, has 50 rows (one per state) and is the input to the ML stage.

## Spark Execution DAGs

Screenshots of the Spark execution DAGs from our Databricks runs:

**CDI (base dataset)**
![Base DAG 1](EDA%20-%20Requirement%203/eda_base_dataset/spark_dag_1.png)
![Base DAG 2](EDA%20-%20Requirement%203/eda_base_dataset/spark_dag_2.png)
![Base DAG 3](EDA%20-%20Requirement%203/eda_base_dataset/spark_dag_3.png)

**SAHIE**
![SAHIE cleaning DAG](EDA%20-%20Requirement%203/eda_sahie/dag_eda.png)
![SAHIE outlier detection DAG](EDA%20-%20Requirement%203/eda_sahie/dag_outlier.png)
