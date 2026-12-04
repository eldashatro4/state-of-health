"""Linear regression of adult diabetes prevalence on state-level ACS and SAHIE features.

Target: CDI "Diabetes among adults", Crude Prevalence, Overall, averaged per state.
Output: ml_diabetes/ (metrics, coefficients, out-of-fold predictions, plots).

Run from the repo root: python scripts/ml_diabetes_regression.py
On Databricks, set the paths below to the Volume paths and set SPARKML_TEMP_DFS_PATH.
"""
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CDI_ZIP = "data/chronic_2016_2020.zip"
CDI_CSV = "data/chronic_2016_2020.csv"
FEATURES_CSV = "merged_dataset/merged_state_health.csv"
OUT_DIR = "ml_diabetes"

TARGET = "diabetes_adult_pct"
TARGET_QUESTION = "Diabetes among adults"
SEED = 42
K_FOLDS = 5

NOT_STATES = ["Puerto Rico", "Virgin Islands", "District of Columbia", "Guam", "United States"]

ACS = [
    "median_household_income",
    "poverty_pct",
    "unemployment_pct",
    "income_150k_plus_pct",
    "avg_commute_min",
    "commute_60plus_pct",
    "crowded_housing_pct",
    "housing_cost_burden_pct",
    "service_jobs_pct",
    "mgmt_prof_jobs_pct",
]
REDUCED = ["poverty_pct", "unemployment_pct", "uninsured_pct",
           "crowded_housing_pct", "avg_commute_min"]
FEATURE_SETS = {
    "reduced_5": REDUCED,
    "acs_10": ACS,
    "acs_10_uninsured_smoking": ACS + ["uninsured_pct", "smoking_pct"],
}

spark = SparkSession.builder.appName("ml_diabetes_regression").getOrCreate()
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(CDI_CSV):
    with zipfile.ZipFile(CDI_ZIP) as z:
        z.extract("chronic_2016_2020.csv", os.path.dirname(CDI_CSV))

target = (spark.read.csv(CDI_CSV, header=True, inferSchema=True)
          .withColumn("DataValue", F.regexp_replace("DataValue", ",", "").cast("double"))
          .dropna(subset=["DataValue"])
          .dropDuplicates()
          .filter((F.col("YearStart") >= 2016) & (F.col("YearEnd") <= 2020))
          .filter(F.col("Topic") == "Diabetes")
          .filter(F.col("Question") == TARGET_QUESTION)
          .filter(F.col("DataValueType") == "Crude Prevalence")
          .filter(F.col("StratificationCategory1") == "Overall")
          .filter(~F.col("LocationDesc").isin(NOT_STATES))
          .groupBy(F.trim("LocationDesc").alias("state_name"))
          .agg(F.round(F.avg("DataValue"), 2).alias(TARGET)))

features_df = (spark.read.csv(FEATURES_CSV, header=True, inferSchema=True)
               .withColumn("state_name", F.trim("state_name"))
               .drop("diabetes_pct"))
df = (features_df.join(target, "state_name", "inner")
      .withColumn("fold", (F.rand(SEED) * K_FOLDS).cast("int"))
      .cache())
n = df.count()
assert n == 50, f"expected 50 states, got {n}"
print(f"Loaded {n} states, target = {TARGET_QUESTION} (crude prevalence)")


def build_pipeline(features):
    assembler = VectorAssembler(inputCols=features, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                            withMean=True, withStd=True)
    lr = LinearRegression(featuresCol="features", labelCol=TARGET, maxIter=100)
    return Pipeline(stages=[assembler, scaler, lr]), lr


def evaluate(pred, metric):
    return RegressionEvaluator(labelCol=TARGET, predictionCol="prediction",
                               metricName=metric).evaluate(pred)


results, coef_rows, all_preds = [], [], {}

for name, features in FEATURE_SETS.items():
    print(f"\n=== {name}: {features}")
    pipeline, lr = build_pipeline(features)

    grid = (ParamGridBuilder()
            .addGrid(lr.regParam, [0.0, 0.01, 0.05, 0.1, 0.2, 0.5])
            .addGrid(lr.elasticNetParam, [0.0, 0.5, 1.0])
            .build())
    cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid,
                        evaluator=RegressionEvaluator(labelCol=TARGET, metricName="rmse"),
                        numFolds=K_FOLDS, seed=SEED, parallelism=4)
    cv_model = cv.fit(df)
    best_lr = cv_model.bestModel.stages[-1]
    reg, enet = best_lr.getRegParam(), best_lr.getElasticNetParam()
    print(f"Best regParam={reg}, elasticNetParam={enet}, CV RMSE={min(cv_model.avgMetrics):.3f}")

    oof = None
    for k in range(K_FOLDS):
        train, test = df.filter(F.col("fold") != k), df.filter(F.col("fold") == k)
        pipe_k, lr_k = build_pipeline(features)
        lr_k.setRegParam(reg).setElasticNetParam(enet)
        pred_k = pipe_k.fit(train).transform(test)
        mean_k = train.agg(F.avg(TARGET)).first()[0]
        pred_k = pred_k.withColumn("baseline", F.lit(mean_k))
        oof = pred_k if oof is None else oof.unionByName(pred_k)
    oof = oof.select("state_abbr", "state_name", TARGET, "prediction", "baseline").cache()

    base_pred = oof.withColumn("prediction", F.col("baseline"))
    row = {
        "feature_set": name,
        "n_features": len(features),
        "regParam": reg,
        "elasticNetParam": enet,
        "cv_rmse": round(evaluate(oof, "rmse"), 3),
        "cv_mae": round(evaluate(oof, "mae"), 3),
        "cv_r2": round(evaluate(oof, "r2"), 3),
        "baseline_rmse": round(evaluate(base_pred, "rmse"), 3),
    }

    final_pipe, final_lr = build_pipeline(features)
    final_lr.setRegParam(reg).setElasticNetParam(enet)
    final_model = final_pipe.fit(df)
    row["train_r2"] = round(evaluate(final_model.transform(df), "r2"), 3)
    coefs = final_model.stages[-1].coefficients.toArray()

    ols_pipe, ols_lr = build_pipeline(features)
    ols_lr.setRegParam(0.0).setSolver("normal")
    ols = ols_pipe.fit(df).stages[-1].summary
    pvals = ols.pValues[:-1]

    for f, c, p in zip(features, coefs, pvals):
        coef_rows.append({"feature_set": name, "feature": f,
                          "std_coefficient": round(float(c), 4), "ols_p_value": round(p, 4)})

    results.append(row)
    all_preds[name] = oof.toPandas()
    print(row)

metrics = pd.DataFrame(results)
coef_df = pd.DataFrame(coef_rows)
metrics.to_csv(os.path.join(OUT_DIR, "metrics.csv"), index=False)
coef_df.to_csv(os.path.join(OUT_DIR, "coefficients.csv"), index=False)
best_name = metrics.sort_values("cv_rmse").iloc[0]["feature_set"]
preds = all_preds[best_name].sort_values("state_name")
preds.to_csv(os.path.join(OUT_DIR, "oof_predictions.csv"), index=False)
print("\n", metrics.to_string(index=False))
print("\n", coef_df.to_string(index=False))
print(f"\nBest feature set: {best_name}")

LABELS = {
    "median_household_income": "Median household income",
    "income_150k_plus_pct": "Income $150k+ %",
    "commute_60plus_pct": "Commute 60+ min %",
    "housing_cost_burden_pct": "Housing cost burden %",
    "service_jobs_pct": "Service jobs %",
    "mgmt_prof_jobs_pct": "Mgmt/professional jobs %",
    "poverty_pct": "Poverty %",
    "unemployment_pct": "Unemployment %",
    "uninsured_pct": "Uninsured %",
    "crowded_housing_pct": "Crowded housing %",
    "avg_commute_min": "Avg commute (min)",
    "smoking_pct": "Smoking %",
}

c = coef_df[coef_df.feature_set == best_name].sort_values("std_coefficient")
fig, ax = plt.subplots(figsize=(8, 0.45 * len(c) + 1.5))
colors = ["#c0392b" if v > 0 else "#2471a3" for v in c.std_coefficient]
ax.barh([LABELS[f] for f in c.feature], c.std_coefficient, color=colors)
for y, (v, p) in enumerate(zip(c.std_coefficient, c.ols_p_value)):
    star = "*" if p < 0.05 else ""
    ax.text(v + (0.02 if v >= 0 else -0.02), y, f"{v:+.2f}{star}", va="center",
            ha="left" if v >= 0 else "right", fontsize=9)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Standardized coefficient (change in diabetes % per 1 SD)")
ax.set_title(f"Factors associated with adult diabetes rates ({best_name})\n(* OLS p < 0.05)")
ax.margins(x=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "coefficients.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(preds[TARGET], preds.prediction, color="#2471a3")
for _, r in preds.iterrows():
    ax.annotate(r.state_abbr, (r[TARGET], r.prediction), fontsize=7,
                xytext=(3, 3), textcoords="offset points")
lo = min(preds[TARGET].min(), preds.prediction.min()) - 0.3
hi = max(preds[TARGET].max(), preds.prediction.max()) + 0.3
ax.plot([lo, hi], [lo, hi], "--", color="gray", label="Perfect prediction")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_xlabel("Actual diabetes %")
ax.set_ylabel("Predicted diabetes % (out-of-fold)")
m = metrics[metrics.feature_set == best_name].iloc[0]
ax.set_title(f"Predicted vs actual diabetes rate\n5-fold CV: R² = {m.cv_r2:.2f}, RMSE = {m.cv_rmse:.2f}")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "predicted_vs_actual.png"), dpi=150)
plt.close(fig)

preds["residual"] = preds[TARGET] - preds.prediction
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(preds.prediction, preds.residual, color="#2471a3")
for _, r in preds[preds.residual.abs() > preds.residual.std() * 1.5].iterrows():
    ax.annotate(r.state_abbr, (r.prediction, r.residual), fontsize=8,
                xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Predicted diabetes % (out-of-fold)")
ax.set_ylabel("Residual (actual − predicted)")
ax.set_title("Residuals by state")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "residuals.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
names = ["Baseline (mean)"] + [n.replace("_", " ") for n in metrics.feature_set]
rmses = [metrics.baseline_rmse.iloc[0]] + list(metrics.cv_rmse)
ax.bar(names, rmses, color=["#999999"] + ["#2471a3"] * len(metrics))
for i, v in enumerate(rmses):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
ax.set_ylabel("Out-of-fold RMSE (diabetes %)")
ax.tick_params(axis="x", labelsize=8)
ax.set_title("Model comparison (lower is better)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=150)
plt.close(fig)

print(f"Saved tables and plots to {OUT_DIR}/")
spark.stop()
