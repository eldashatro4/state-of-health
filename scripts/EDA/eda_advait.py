# Databricks notebook source
# MAGIC %pip install seaborn
# MAGIC from pyspark.sql import functions as F
# MAGIC import seaborn as sns
# MAGIC import matplotlib.pyplot as plt
# MAGIC from scipy import stats
# MAGIC import numpy as np
# MAGIC
# MAGIC file_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"

# COMMAND ----------

df = spark.read.parquet(file_path)

# pdf = pd.read_excel(pop_path, sheet_name=0)
# pdf.columns = [str(col).strip() for col in pdf.columns]
# pop_df = spark.createDataFrame(pdf)
# pop_df = pop_df.dropna()
# pop_df = pop_df.withColumn(
#     "Geographic Area",
#     F.trim(F.regexp_replace(F.col("Geographic Area"), r"^\.", "")),
# )

# COMMAND ----------

df.columns

# COMMAND ----------

# Select subset for inspection
subset = df.select("YearStart", "YearEnd", "Question", "LocationDesc", "DataValueType", "DataValueUnit", "Oral_Health_Overall_Overall", "Tobacco_Overall_Overall", "Asthma_Overall_Overall")
subset.show()

# COMMAND ----------

temp = subset.filter(F.col("Asthma_Overall_Overall").isNotNull())
temp.groupby("Question").count().orderBy(F.desc("count")).show()
temp.groupby("LocationDesc").count().orderBy(F.asc("count")).show()
print(temp.select("LocationDesc").distinct().count()) # All states are represented so we can use `Current asthma among adults` as one feature

# COMMAND ----------

temp_2 = subset.filter(F.col("Tobacco_Overall_Overall").isNotNull()) # Current cigarette smoking among adults
# temp_2.groupby("Question").count().orderBy(F.desc("count")).show()
temp_2.filter(F.col("Question") == "Current cigarette smoking among adults").groupby("LocationDesc").count().orderBy(F.asc("count")).show()
print(temp_2.filter(F.col("Question") == "Current cigarette smoking among adults").select("LocationDesc").distinct().count()) # All 50 states represented so we can use 'Current cigarette smoking among adults'

# COMMAND ----------

temp_3 = subset.filter(F.col("Oral_Health_Overall_Overall").isNotNull()) # Visited dentist or dental clinic in the past year among adults
# temp_3.groupby("Question").count().orderBy(F.desc("count")).show()
temp_3.filter(F.col("Question") == "Visited dentist or dental clinic in the past year among adults").groupby("LocationDesc").count().orderBy(F.asc("count")).show()
print(temp_3.filter(F.col("Question") == "Visited dentist or dental clinic in the past year among adults").select("LocationDesc").distinct().count()) # All states represented in `Visited dentist or dental clinic in the past year among adults` so we can use it as a feature

# COMMAND ----------

subset = subset.filter(
    (F.col("Question") == "Current cigarette smoking among adults") |
    (F.col("Question") == "Visited dentist or dental clinic in the past year among adults") |
    (F.col("Question") == "Current asthma among adults")
)

subset = subset.filter(F.col("DataValueType") == "Crude Prevalence")

# COMMAND ----------

subset.show()

# COMMAND ----------

asthma_df = subset.filter(F.col("Question") == "Current asthma among adults")
asthma_df = (
    asthma_df.groupBy("LocationDesc")
    .agg(F.avg(F.col("Asthma_Overall_Overall").cast("double")).alias("asthma_rate"))
    .select("LocationDesc", "asthma_rate")
)

oral_df = subset.filter(F.col("Question") == "Visited dentist or dental clinic in the past year among adults")
oral_df = (
    oral_df.groupBy("LocationDesc")
    .agg(F.avg(F.col("Oral_Health_Overall_Overall").cast("double")).alias("dentist_visits"))
    .select("LocationDesc", "dentist_visits")
)

cig_df = subset.filter(F.col("Question") == "Current cigarette smoking among adults")
cig_df = (
    cig_df.groupBy("LocationDesc")
    .agg(F.avg(F.col("Tobacco_Overall_Overall").cast("double")).alias("smokers"))
    .select("LocationDesc", "smokers")
)

# COMMAND ----------

asthma_df.show()
print(asthma_df.filter(F.col("asthma_rate").isNotNull()).count())

# COMMAND ----------

oral_df.show()
print(oral_df.filter(F.col("dentist_visits").isNotNull()).count())

# COMMAND ----------

cig_df.show()
print(cig_df.filter(F.col("smokers").isNotNull()).count())

# COMMAND ----------

# Combine all three dataframes
temp_df = cig_df.join(asthma_df, on = "LocationDesc", how = "outer")
full_df = oral_df.join(temp_df, on = "LocationDesc", how = "outer")

# COMMAND ----------

null_counts = full_df.select([
    F.sum(F.col(c).isNull().cast("int")).alias(c) 
    for c in full_df.columns
])

null_counts.show()

# COMMAND ----------

full_df.show()

# COMMAND ----------

full_df.select("dentist_visits", "smokers", "asthma_rate").summary().show() # Summary statistics

# COMMAND ----------

# Side by side box plots + outlier detection -- No outliers
pdf = full_df.toPandas()
sns.set_theme(style="darkgrid", palette="muted")

long_df = pdf[['dentist_visits', 'smokers', 'asthma_rate']].melt(
    value_vars=['dentist_visits', 'smokers', 'asthma_rate'],
    var_name="metric",
    value_name="rate",
).dropna(subset=["rate"])

plt.figure(figsize=(8, 5))
ax = sns.boxplot(data=long_df, x="metric", y="rate")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["Adults with an Annual Dental Visit", "Adults who Smoke", "Adults with Asthma"])
plt.title("Box Plots of Selected Health Indicator Rates")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()

# COMMAND ----------

# Scatter plots
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=pdf, x="smokers", y="asthma_rate")
plt.title("Smoking Rate vs Asthma Rate")
plt.xlabel("% of Adults who Smoke")
plt.ylabel("% of Adults with Asthma")

plt.tight_layout()
plt.show()

# COMMAND ----------

res = stats.linregress(pdf['smokers'], pdf['dentist_visits'])
slope = res.slope
intercept = res.intercept
r_squared = res.rvalue**2

x_line = np.linspace(pdf['smokers'].min(), pdf['smokers'].max(), 200)
y_line = slope * x_line + intercept

print(r_squared)

fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=pdf, x="smokers", y="dentist_visits")
plt.title("Smoking Rate vs Dental Visits")
plt.xlabel("% of Adults who Smoke")
plt.ylabel("% of Adults with an Annual Dental Visit")

plt.plot(
    x_line,
    y_line,
    color="crimson",
    linewidth=2,
    label=f"Best fit (R^2 = {r_squared:.3f})",
)

plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

