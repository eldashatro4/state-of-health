from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.sql.types import DoubleType

cleaned_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"
output_dir = "/Volumes/workspace/default/health_data_volume/state_clustering_outputs"

cleaned_df = spark.read.format("parquet").load(cleaned_path)

# Identifying non-feature columns vs. pivoted numeric feature columns
meta_cols = {"YearStart", "YearEnd", "LocationDesc", "Question", "DataValueType", "DataValueUnit"}
feature_cols = [c for c in cleaned_df.columns if c not in meta_cols]

# Casting feature columns to double and average across all years per state (LocationDesc)
state_df = (
    cleaned_df
    .filter(F.col("LocationDesc").isNotNull())
    .groupBy("LocationDesc")
    .agg(
        F.count("*").alias("num_source_rows"),
        F.min("YearStart").alias("min_year"),
        F.max("YearEnd").alias("max_year"),
        *[F.avg(F.col(c).cast("double")).alias(c) for c in feature_cols]
    )
    .fillna(0.0, subset=feature_cols)
)

# Assembling and standardizing state-averaged features
assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="raw_features",
    handleInvalid="skip"
)
assembled_df = assembler.transform(state_df)

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="scaled_features",
    withMean=True,
    withStd=True
)
scaled_df = scaler.fit(assembled_df).transform(assembled_df)

# 2D PCA on state-averaged (over 4 years) scaled features 
pca = PCA(k=2, inputCol="scaled_features", outputCol="pca_features")
pca_model = pca.fit(scaled_df)
pca_df = pca_model.transform(scaled_df)

ev = pca_model.explainedVariance.toArray()
for i, ratio in enumerate(ev, start=1):
    print(f"PC{i} explained variance: {ratio:.4f} ({ratio * 100:.2f}%)")
print(f"Total variance explained (PC1 + PC2): {ev.sum():.4f} ({ev.sum() * 100:.2f}%)\n")

get_pc1 = F.udf(lambda v: float(v[0]) if v is not None else None, DoubleType())
get_pc2 = F.udf(lambda v: float(v[1]) if v is not None else None, DoubleType())

pca_df = (
    pca_df
    .withColumn("PC1", get_pc1(F.col("pca_features")))
    .withColumn("PC2", get_pc2(F.col("pca_features")))
)

pca_2d_assembler = VectorAssembler(
    inputCols=["PC1", "PC2"],
    outputCol="pca_2d_vec",
    handleInvalid="skip"
)
features_df = pca_2d_assembler.transform(pca_df).cache()

# Finding Optimal k Separately for Original Scaled vs. 2D PCA 
evaluator = ClusteringEvaluator(
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

k_candidates = range(2, 9)  
orig_metrics = []
pca_metrics = []

for k in k_candidates:
    km_o = KMeans(k=k, seed=42, featuresCol="scaled_features", predictionCol="pred_orig").fit(features_df)
    df_o = km_o.transform(features_df)
    sil_o = evaluator.evaluate(
        df_o.withColumnRenamed("pred_orig", "prediction").withColumnRenamed("scaled_features", "features")
    )
    wssse_o = km_o.summary.trainingCost
    orig_metrics.append((k, sil_o, wssse_o))

    km_p = KMeans(k=k, seed=42, featuresCol="pca_2d_vec", predictionCol="pred_pca").fit(features_df)
    df_p = km_p.transform(features_df)
    sil_p = evaluator.evaluate(
        df_p.withColumnRenamed("pred_pca", "prediction").withColumnRenamed("pca_2d_vec", "features")
    )
    wssse_p = km_p.summary.trainingCost
    pca_metrics.append((k, sil_p, wssse_p))

print("=== Optimal k Search: ORIGINAL Scaled Features ===")
for k, sil, wssse in orig_metrics:
    print(f"k={k}: Silhouette={sil:.4f} | WSSSE={wssse:.2f}")
best_k_orig = max(orig_metrics, key=lambda x: x[1])[0]
print(f"--> Highest silhouette k (Original): {best_k_orig}\n")

print("=== Optimal k Search: 2D PCA Features ===")
for k, sil, wssse in pca_metrics:
    print(f"k={k}: Silhouette={sil:.4f} | WSSSE={wssse:.2f}")
best_k_pca = max(pca_metrics, key=lambda x: x[1])[0]
print(f"--> Highest silhouette k (2D PCA):       {best_k_pca}\n")

# Fit final models using each space's selected k (override best_k_* if elbow plot favors another k)
final_k_orig = best_k_orig
final_k_pca = best_k_pca

final_km_orig = KMeans(
    k=final_k_orig, seed=42, featuresCol="scaled_features", predictionCol="cluster_orig"
).fit(features_df)

final_km_pca = KMeans(
    k=final_k_pca, seed=42, featuresCol="pca_2d_vec", predictionCol="cluster_pca_2d"
).fit(features_df)

final_df = final_km_pca.transform(final_km_orig.transform(features_df))

results_df = final_df.select(
    "LocationDesc",
    "num_source_rows",
    "min_year",
    "max_year",
    "PC1",
    "PC2",
    "cluster_orig",
    "cluster_pca_2d",
    *feature_cols
)

display(results_df.orderBy("LocationDesc"))

# --- Save Results in Reusable Formats ---
results_df.write.mode("overwrite").parquet(f"{output_dir}/state_clusters_parquet")

pdf_out = results_df.toPandas().sort_values("LocationDesc")
pdf_out.to_csv(f"{output_dir}/state_clusters.csv", index=False)
pdf_out.to_json(f"{output_dir}/state_clusters.json", orient="records", indent=2)

print(f"Saved results to:\n  - {output_dir}/state_clusters_parquet\n  - {output_dir}/state_clusters.csv\n  - {output_dir}/state_clusters.json")