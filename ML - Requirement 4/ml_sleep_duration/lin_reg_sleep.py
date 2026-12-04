from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

base_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
merge_path = "/Volumes/workspace/default/health_data_volume/merged_state_health.csv"

# COMMAND ----------

df = spark.read.parquet(base_path)
feature_df = spark.read.format("csv") \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .load(merge_path)

feature_df = feature_df[['state_name', 'median_household_income',
       'avg_commute_min', 'service_jobs_pct', 'mgmt_prof_jobs_pct']]

# COMMAND ----------

# We are looking at short sleep duration in adults.
# COMMAND ----------
df = spark.read.parquet(base_path + "/cleaned_base_cdi")
df.columns

# COMMAND ----------
# View the questions in the selected column and check that all 50 states have data.
# COMMAND ----------
selected_column = "Sleep_Overall_Overall"

temp = df.filter(F.col(selected_column).isNotNull())
temp.groupby("Question").count().orderBy(F.desc("count")).show(truncate=False)
temp.groupby("LocationDesc").count().orderBy(F.asc("count")).show()
print("Number of States: ", temp.select("LocationDesc").distinct().count())

# COMMAND ----------

# Pick a question and data type. Check that all 50 states are included.
# COMMAND ----------
category = "Short sleep duration among adults"

temp = temp.filter(F.col("Question") == category)
print("Data Type: ", temp.select("DataValueType").distinct().collect())
print("Unit: ", temp.select("DataValueUnit").distinct().collect())

# COMMAND ----------

temp = temp.filter(F.col("DataValueType") == "Crude Prevalence") # Pick data type

print("Number of States: ", temp.select("LocationDesc").distinct().count())

# COMMAND ----------

temp.groupby("LocationDesc").count().orderBy(F.asc("count")).show()

# COMMAND ----------

temp.show()

# COMMAND ----------

# Average the data across years for each state.
# COMMAND ----------

avg_df = (
    temp.groupBy("LocationDesc")
    .agg(
        F.avg(F.col("Sleep_Overall_Overall").cast("double"))
        .alias("sleep_rate")
    )
)

avg_df.printSchema()
display(avg_df)

print(temp.count())

# COMMAND ----------

avg_df.show()

# COMMAND ----------

# Combine the sleep data with the feature data.
# COMMAND ----------

feature_df.columns

# COMMAND ----------

joined_df = avg_df.join(
    feature_df, 
    avg_df.LocationDesc == feature_df.state_name,
    how = "left"
).drop("LocationDesc")

# COMMAND ----------

# Check states and missing values
print("Number of States: ", joined_df.select("state_name").distinct().count())
print("Null Values Merged: ", joined_df.filter(F.col("sleep_rate").isNull()).count())

# COMMAND ----------

joined_df.show()

# COMMAND ----------

# Pick the target and features
target_col = "sleep_rate"
candidate_feature_cols = [
    c for c in joined_df.columns if c not in ["state_name", target_col]
]

# Count missing values
null_counts_row = (
    joined_df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c)
        for c in candidate_feature_cols
    ])
    .collect()[0]
    .asDict()
)

# Drop features with missing values
dropped_cols = [c for c, cnt in null_counts_row.items() if cnt > 0]
feature_cols = [c for c in candidate_feature_cols if c not in dropped_cols]

print("Dropped feature columns due to nulls:", dropped_cols)
print("Retained feature columns:", feature_cols)

# Drop rows with missing target values
clean_df = joined_df.select([target_col] + feature_cols).filter(
    F.col(target_col).isNotNull()
)

assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
assembled_df = assembler.transform(clean_df).select(
    "features", F.col(target_col).cast("double").alias("label")
)

# Train the linear regression model
lr = LinearRegression(
    featuresCol="features",
    labelCol="label",
    fitIntercept=True,
    regParam=0.0,
    elasticNetParam=0.0,
)
model = lr.fit(assembled_df)

# COMMAND ----------

# Print t-values and p-values
for feature, t_val, p_val in zip(
    feature_cols, model.summary.tValues, model.summary.pValues
):
  print(f"{feature:26s} | t = {t_val:8.4f} | p = {p_val:.6f}")

print(f"\nIntercept: {model.intercept:.4f}")

display(assembled_df)