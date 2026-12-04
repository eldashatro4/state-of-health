# Databricks notebook source
# MAGIC %pip install seaborn
# MAGIC from pyspark.ml.feature import VectorAssembler
# MAGIC from pyspark.ml.regression import RandomForestRegressor
# MAGIC from pyspark.sql import functions as F
# MAGIC from pyspark.ml.evaluation import RegressionEvaluator
# MAGIC import pandas as pd
# MAGIC import seaborn as sns
# MAGIC import matplotlib.pyplot as plt
# MAGIC import numpy as np

# COMMAND ----------

base_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
merge_path = "/Volumes/workspace/default/health_data_volume/merged_state_health.csv"

# COMMAND ----------

df = spark.read.parquet(base_path)
feature_df = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load(merge_path)

feature_df = feature_df[['state_name', 'median_household_income',
       'poverty_pct', 'unemployment_pct', 'income_150k_plus_pct',
       'avg_commute_min', 'commute_60plus_pct', 'crowded_housing_pct',
       'housing_cost_burden_pct', 'service_jobs_pct', 'mgmt_prof_jobs_pct']]

# COMMAND ----------

df.columns

# COMMAND ----------

selected_column = "Mental_Health_Overall_Overall"

temp = df.filter(F.col(selected_column).isNotNull())
temp.groupby("Question").count().orderBy(F.desc("count")).show(truncate=False)
# temp.groupby("LocationDesc").count().orderBy(F.asc("count")).show()
# print("Number of States: ", temp.select("LocationDesc").distinct().count())

# COMMAND ----------

category = "Average mentally unhealthy days among adults"

temp = temp.filter(F.col("Question") == category)
print("Data Type: ", temp.select("DataValueType").distinct().collect())
print("Unit: ", temp.select("DataValueUnit").distinct().collect())

# COMMAND ----------

temp = temp.filter(F.col("DataValueType") == "Crude Mean") # Filter as needed before running the line below

print("Number of States: ", temp.select("LocationDesc").distinct().count())

# COMMAND ----------

temp.groupby("LocationDesc").count().orderBy(F.asc("count")).show()

# COMMAND ----------

temp.show()

# COMMAND ----------

avg_df = (
    temp.groupBy("LocationDesc")
    .agg(F.avg(F.col(selected_column).cast("double")).alias("bad_rate")) # If changing this alias, change selection below
    .select("LocationDesc", "bad_rate")
)

# COMMAND ----------

avg_df.show()

# COMMAND ----------

feature_df.columns

# COMMAND ----------

joined_df = avg_df.join(
    feature_df, 
    avg_df.LocationDesc == feature_df.state_name,
    how = "left"
).drop("LocationDesc")

# COMMAND ----------

# Ensure all states are represented, and no null values are added
print("Number of States: ", joined_df.select("state_name").distinct().count())
print("Null Values Merged: ", joined_df.filter(F.col("bad_rate").isNull()).count())

# COMMAND ----------

joined_df.show()

# COMMAND ----------

# Choose target variable and exclude non-feature columns like state_name
target_col = "bad_rate"
candidate_feature_cols = [
    c for c in joined_df.columns if c not in ["state_name", "avg_commute_min", "crowded_housing_pct", "income_150k_plus_pct", "service_jobs_pct", target_col]
]

# candidate_feature_cols = [
#     c for c in joined_df.columns if c not in ["state_name", target_col]
# ]

# Drop only predictor columns that contain null values, keeping all rows
null_counts_row = (
    joined_df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in candidate_feature_cols
    ])
    .collect()[0]
    .asDict()
)
dropped_cols = [c for c, cnt in null_counts_row.items() if cnt > 0]
feature_cols = [c for c in candidate_feature_cols if c not in dropped_cols]

# Keep all rows (only exclude rows where target_col itself is null)
clean_df = joined_df.select([target_col] + feature_cols).filter(
    F.col(target_col).isNotNull()
)

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
assembled_df = assembler.transform(clean_df).select(
    "features", F.col(target_col).cast("double").alias("label")
)

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="label",
    impurity="variance",
    numTrees=50,
    maxDepth=3,
    seed=42,
)
rf_model = rf.fit(assembled_df)

# COMMAND ----------

predictions = rf_model.transform(assembled_df)
r2 = RegressionEvaluator(
    labelCol="label", predictionCol="prediction", metricName="r2"
).evaluate(predictions)

print("R^2: ", r2)

importances = sorted(
    zip(feature_cols, rf_model.featureImportances.toArray()),
    key=lambda x: x[1],
    reverse=True,
)
print("RandomForestRegressor feature importances:")
for feat, imp in importances:
  print(f"{feat:26s} | importance = {imp:.4f}")

print("\nSample tree (tree 0) split rules:")
print(rf_model.trees[0].toDebugString)

# COMMAND ----------

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_model.featureImportances.toArray(),
}).sort_values("importance", ascending=False)

feature_label_map = {
    "income_150k_plus_pct": "High Income ($150k+ %)",
    "poverty_pct": "Poverty %",
    "crowded_housing_pct": "Crowded Housing %",
    "housing_cost_burden_pct": "Housing Cost Burden %",
    "unemployment_pct": "Unemployment %",
    "avg_commute_min": "Avg. Commute Time in Minutes",
    "commute_60plus_pct": "Commute over Hour %",
    "mgmt_prof_jobs_pct": "Mgmt. & Prof. Jobs %",
    "service_jobs_pct": "Service Jobs %",
    "median_household_income": "Median Household Income"
}

# COMMAND ----------

sns.set_theme(style='darkgrid')

ax = sns.barplot(data=imp_df, x="importance", y="feature", color="#1f77b4")

# Remap existing y-tick labels in their exact current order
current_labels = [tick.get_text() for tick in ax.get_yticklabels()]
remapped_labels = [
    feature_label_map.get(lbl, lbl) for lbl in current_labels
]
ax.set_yticks(ax.get_yticks())
ax.set_yticklabels(remapped_labels)

plt.title("Random Forest Feature Importances")
plt.xlabel("Feature Importance")
plt.ylabel("")
plt.tight_layout()
plt.show()

# COMMAND ----------

