# Databricks notebook source
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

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
    c for c in joined_df.columns if c not in ["state_name", "median_household_income", "commute_60plus_pct", "avg_commute_min", "income_150k_plus_pct", "poverty_pct", "service_jobs_pct", target_col]
]

# Count nulls per candidate feature column in one pass
null_counts_row = (
    joined_df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in candidate_feature_cols
    ])
    .collect()[0]
    .asDict()
)

# Keep only columns with 0 nulls (drop columns with nulls, not rows)
dropped_cols = [c for c, cnt in null_counts_row.items() if cnt > 0]
feature_cols = [c for c in candidate_feature_cols if c not in dropped_cols]

print("Dropped feature columns due to nulls:", dropped_cols)
print("Retained feature columns:", feature_cols)

# Keep all rows (only exclude rows where the target label itself is null)
clean_df = joined_df.select([target_col] + feature_cols).filter(
    F.col(target_col).isNotNull()
)

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
assembled_df = assembler.transform(clean_df).select(
    "features", F.col(target_col).cast("double").alias("label")
)

# Fit unregularized OLS linear regression with intercept
lr = LinearRegression(
    featuresCol="features",
    labelCol="label",
    fitIntercept=True,
    regParam=0.0,
    elasticNetParam=0.0,
)
model = lr.fit(assembled_df)

# COMMAND ----------

print(f"Training R2: {model.summary.r2}")
print(f"Adjusted R2: {model.summary.r2adj}")

# COMMAND ----------

# Print p-values (and t-values) for every retained feature
for feature, t_val, p_val in zip(
    feature_cols, model.summary.tValues, model.summary.pValues
):
  print(f"{feature:26s} | t = {t_val:8.4f} | p = {p_val}")

print(f"\nIntercept: {model.intercept:.4f}")

# COMMAND ----------

