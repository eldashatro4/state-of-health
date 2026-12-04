# Databricks notebook source
# MAGIC %%capture
# MAGIC !pip install seaborn
# MAGIC %restart_python

# COMMAND ----------

from pyspark.sql import functions as F
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np

file_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
df = spark.read.parquet(file_path)

# --- Configuration ---
SELECTED_METRICS = [
    {
        "col": "Alcohol_Overall_Overall",
        "question": None,  
        "alias": "alcohol_rate",
        "short_label": "Alcohol Use (%)",
        "axis_label": "Mean Crude Prevalence of Alcohol Indicators (%)",
    },
    {
        "col": "Diabetes_Overall_Overall",
        "question": None,
        "alias": "diabetes_rate",
        "short_label": "Diabetes (%)",
        "axis_label": "Mean Crude Prevalence of Diabetes Indicators (%)",
    },
    {
        "col": "Mental_Health_Overall_Overall",
        "question": None,
        "alias": "mental_health_rate",
        "short_label": "Mental Health (%)",
        "axis_label": "Mean Crude Prevalence of Mental Health Indicators (%)",
    },
    {
        "col": "Immunization_Overall_Overall",
        "question": None,
        "alias": "immunization_rate",
        "short_label": "Immunization (%)",
        "axis_label": "Mean Crude Prevalence of Immunization Indicators (%)",
    },
]
VALUE_TYPE_FILTER = "Crude Prevalence"
# -------------------------------------------------------------

selected_cols = [m["col"] for m in SELECTED_METRICS]
aliases = [m["alias"] for m in SELECTED_METRICS]
short_labels = [m["short_label"] for m in SELECTED_METRICS]
axis_labels = [m["axis_label"] for m in SELECTED_METRICS]

base_cols = [
    "YearStart",
    "YearEnd",
    "Question",
    "LocationDesc",
    "DataValueType",
    "DataValueUnit",
]
subset = df.select(*base_cols, *selected_cols)

# Filter to Crude Prevalence
if VALUE_TYPE_FILTER and "DataValueType" in df.columns:
    if subset.filter(F.col("DataValueType") == VALUE_TYPE_FILTER).limit(1).count() > 0:
        subset = subset.filter(F.col("DataValueType") == VALUE_TYPE_FILTER)

# Print exact Questions included under each column
for m in SELECTED_METRICS:
    q_df = subset.filter(F.col(m["col"]).isNotNull())
    if m["question"]:
        q_df = q_df.filter(F.col("Question") == m["question"])
    distinct_states = q_df.select("LocationDesc").distinct().count()
    print(f"\n=== {m['col']} ({distinct_states} distinct states non-null) ===")
    q_df.groupBy("Question").count().orderBy(F.desc("count")).show(truncate=False)



# COMMAND ----------

# Aggregate state-level averages (2016-2020) and join
full_df = None
for m in SELECTED_METRICS:
    q_df = subset.filter(F.col(m["col"]).isNotNull())
    if m["question"]:
        q_df = q_df.filter(F.col("Question") == m["question"])
    metric_df = (
        q_df.groupBy("LocationDesc")
        .agg(F.avg(F.col(m["col"]).cast("double")).alias(m["alias"]))
    )
    full_df = metric_df if full_df is None else full_df.join(metric_df, on="LocationDesc", how="outer")

# Trigger a Spark action (this generates a Spark Job & DAG you can screenshot)
print("\nNull counts per state-level metric:")
full_df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in full_df.columns]).show()

print("\nSummary statistics across U.S. states:")
full_df.select(*aliases).summary().show()



# COMMAND ----------

# Convert to Pandas for Outlier Inspection & Visualizations
pdf = full_df.toPandas()

# Print 1.5 * IQR outliers
for col_name in aliases:
    q1 = pdf[col_name].quantile(0.25)
    q3 = pdf[col_name].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = pdf[(pdf[col_name] < lower) | (pdf[col_name] > upper)][["LocationDesc", col_name]]
    print(f"Outliers for {col_name} [{lower:.2f}, {upper:.2f}]:")
    print(outliers.to_string(index=False) if not outliers.empty else "None", "\n")

sns.set_theme(style="darkgrid", palette="muted")

# COMMAND ----------

# Side-by-side box plots
long_df = pdf[aliases].melt(
    value_vars=aliases,
    var_name="metric",
    value_name="rate",
).dropna(subset=["rate"])

plt.figure(figsize=(10, 5.5))
ax = sns.boxplot(data=long_df, x="metric", y="rate")
ax.set_xticks(range(len(aliases)))
ax.set_xticklabels(short_labels)
plt.title("Distribution of State-Level Health Indicators (2016–2020 Mean Crude Prevalence)")
plt.xlabel("Health Indicator Category (Overall Population)")
plt.ylabel("Mean Crude Prevalence (%)")
plt.tight_layout()
plt.show()



# COMMAND ----------

# Pairwise scatter plots with descriptive axis labels and linear regression lines
for i in range(len(aliases)):
    for j in range(i + 1, len(aliases)):
        x_col, y_col = aliases[i], aliases[j]
        x_ax_lbl, y_ax_lbl = axis_labels[i], axis_labels[j]
        x_short, y_short = short_labels[i].replace("\n", " "), short_labels[j].replace("\n", " ")

        pair_df = pdf[[x_col, y_col]].dropna()
        if len(pair_df) < 2:
            continue

        res = stats.linregress(pair_df[x_col], pair_df[y_col])
        r_squared = res.rvalue ** 2
        x_line = np.linspace(pair_df[x_col].min(), pair_df[x_col].max(), 200)
        y_line = res.slope * x_line + res.intercept

        print(f"R-squared ({x_col} vs {y_col}): {r_squared:.4f} | p-value: {res.pvalue:.4e}")

        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=pair_df, x=x_col, y=y_col, s=55)
        plt.plot(
            x_line,
            y_line,
            color="crimson",
            linewidth=2,
            label=f"Linear fit ($R^2$ = {r_squared:.3f}, p = {res.pvalue:.3f})",
        )
        plt.title(f"{x_short} vs. {y_short} Across U.S. States (2016–2020)")
        plt.xlabel(x_ax_lbl)
        plt.ylabel(y_ax_lbl)
        plt.legend()
        plt.tight_layout()
        plt.show()