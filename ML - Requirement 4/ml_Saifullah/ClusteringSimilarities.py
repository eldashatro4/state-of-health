import os
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession, functions as F

output_dir = "/Volumes/workspace/default/health_data_volume/state_clustering_outputs"
csv_path = f"{output_dir}/state_clusters.csv"
parquet_path = f"{output_dir}/state_clusters_parquet"
cleaned_path = "/Volumes/workspace/default/health_data_volume/cleaned_base_cdi"

spark = SparkSession.builder.getOrCreate()

# Loading saved cluster labels
if os.path.exists(parquet_path):
    clusters_df = spark.read.parquet(parquet_path).toPandas()
elif os.path.exists(csv_path):
    clusters_df = pd.read_csv(csv_path)
else:
    raise FileNotFoundError(f"Could not find clustering results at {csv_path} or {parquet_path}.")


keep_cluster_cols = [c for c in ["LocationDesc", "cluster_orig", "cluster_pca_2d"] if c in clusters_df.columns]
clusters_df = clusters_df[keep_cluster_cols].drop_duplicates(subset=["LocationDesc"])
clusters_df['cluster_orig'] = clusters_df['cluster_orig'].astype(int) + 1
clusters_df['cluster_pca_2d'] = clusters_df['cluster_pca_2d'].astype(int) + 1

# Loading ONLY metadata + *Overall* columns, filtering once
raw_df = spark.read.parquet(cleaned_path)
meta_cols = {"YearStart", "YearEnd", "LocationDesc", "Question", "DataValueType", "DataValueUnit"}
present_meta = [c for c in meta_cols if c in raw_df.columns]

overall_cols = [c for c in raw_df.columns if c not in meta_cols and "overall" in c.lower()]
if not overall_cols:
    raise ValueError("No columns containing 'Overall' were found.")


slim_df = raw_df.select(*present_meta, *overall_cols)
if "DataValueType" in slim_df.columns:
    slim_df = slim_df.filter(F.col("DataValueType") == "Crude Prevalence")

slim_df = slim_df.filter(F.col("LocationDesc").isNotNull()).cache()
slim_df.count()  


# pulling slim rows to Pandas once so question counts & per-question state means run in memory
pdf_raw = slim_df.toPandas()
slim_df.unpersist()

for col in overall_cols:
    pdf_raw[col] = pd.to_numeric(pdf_raw[col], errors="coerce")


top_question_map = {}
unit_map = {}
type_map = {}
state_q_series = {}

# print("=== Top Question Selected Per *Overall* Column ===")
for col in overall_cols:
    valid_rows = pdf_raw.dropna(subset=[col, "Question", "LocationDesc"])
    if valid_rows.empty:
        continue

    q_counts = valid_rows.groupby("Question").size().sort_values(ascending=False)
    top_q = q_counts.index[0]
    top_cnt = int(q_counts.iloc[0])
    top_question_map[col] = top_q

    q_rows = valid_rows.loc[valid_rows["Question"] == top_q]

    # Extracting the most common DataValueUnit for this question
    unit_val = "%"
    if "DataValueUnit" in q_rows.columns:
        u_counts = q_rows["DataValueUnit"].dropna()
        if not u_counts.empty:
            unit_val = str(u_counts.mode().iloc[0])
    unit_map[col] = unit_val

    # Extracting the most common DataValueType for this question
    type_val = "N/A"
    if "DataValueType" in q_rows.columns:
        t_counts = q_rows["DataValueType"].dropna()
        if not t_counts.empty:
            type_val = str(t_counts.mode().iloc[0])
    type_map[col] = type_val

    # State average across years for ONLY this column's top Question
    state_q_series[col] = q_rows.groupby("LocationDesc")[col].mean()

    # print(f"• {col} ({top_cnt} rows) -> \"{top_q}\" [{unit_val} | {type_val}]")


state_q_pd = pd.DataFrame(state_q_series).reset_index()
merged_df = clusters_df.merge(state_q_pd, on="LocationDesc", how="inner")
active_features = list(top_question_map.keys())


def summarize_cluster_features(
    data_df: pd.DataFrame,
    cluster_col: str,
    top_n: int = 5,
    rank_diff_by_z: bool = True,
):
    """
    For each cluster separately:
      1. Prints top `top_n` tightest features (smallest within-cluster std dev).
      2. Prints top `top_n` features with the biggest difference vs. all other clusters
         (using each feature's top Question, unit, and value type).
    """
    valid_df = data_df.dropna(subset=[cluster_col]).copy()
    clusters = sorted(valid_df[cluster_col].unique())

    # Precompute global mean and std per feature across valid clustered rows for z-diff ranking
    global_stats = {}
    for col in active_features:
        s_all = pd.to_numeric(valid_df[col], errors="coerce").dropna()
        if len(s_all) >= 2 and s_all.std(ddof=1) > 0:
            global_stats[col] = (float(s_all.mean()), float(s_all.std(ddof=1)))

    for cid in clusters:
        grp = valid_df[valid_df[cluster_col] == cid]
        others = valid_df[valid_df[cluster_col] != cid]

        tight_rows = []
        diff_rows = []

        for col in active_features:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            other_vals = pd.to_numeric(others[col], errors="coerce").dropna()

            u = unit_map.get(col, "%")
            t = type_map.get(col, "N/A")
            q = top_question_map.get(col, "N/A")

            # 1) Tightness metrics within current cluster
            if len(vals) >= 2:
                q25, q75 = np.percentile(vals, [25, 75])
                tight_rows.append({
                    "feature": col,
                    "question": q,
                    "std": float(vals.std(ddof=1)),
                    "iqr": float(q75 - q25),
                    "mean": float(vals.mean()),
                    "unit": u,
                    "type": t,
                })

            # 2) Difference between this cluster's mean and all other clusters' mean
            if len(vals) >= 1 and len(other_vals) >= 1:
                c_mean = float(vals.mean())
                o_mean = float(other_vals.mean())
                raw_diff = c_mean - o_mean
                _, g_std = global_stats.get(col, (0.0, 1.0))
                z_diff = raw_diff / g_std if g_std > 0 else 0.0

                diff_rows.append({
                    "feature": col,
                    "question": q,
                    "cluster_mean": c_mean,
                    "other_mean": o_mean,
                    "raw_diff": raw_diff,
                    "abs_raw_diff": abs(raw_diff),
                    "z_diff": z_diff,
                    "abs_z_diff": abs(z_diff),
                    "unit": u,
                    "type": t,
                })

        print(f"\n==================== Cluster {cid} ({len(grp)} states) ====================")

        if tight_rows:
            tight_df = (
                pd.DataFrame(tight_rows)
                .sort_values("std", ascending=True)
                .head(top_n)
                .reset_index(drop=True)
            )
            print(f"--- Top {len(tight_df)} Tightest *Overall* Features ---")
            for idx, r in tight_df.iterrows():
                u, t = r["unit"], r["type"]
                print(
                    f"  {idx + 1}. {r['feature']} | "
                    f"Std Dev: {r['std']:.2f} {u} | "
                    f"IQR: {r['iqr']:.2f} {u} | "
                    f"Cluster Mean: {r['mean']:.2f} {u} ({t})\n"
                    f"     Question: \"{r['question']}\""
                )
        print('\n\n')
        if diff_rows:
            sort_col = "abs_z_diff" if rank_diff_by_z else "abs_raw_diff"
            diff_df = (
                pd.DataFrame(diff_rows)
                .sort_values(sort_col, ascending=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            rank_mode = "standardized diff |z|" if rank_diff_by_z else "raw diff"
            print(f"--- Top {len(diff_df)} Biggest Differences vs. Other Clusters ({rank_mode}) ---")
            for idx, r in diff_df.iterrows():
                u, t = r["unit"], r["type"]
                sign = "+" if r["raw_diff"] >= 0 else ""
                print(
                    f"  {idx + 1}. {r['feature']} | "
                    f"Diff vs Others: {sign}{r['raw_diff']:.2f} {u} (z={sign}{r['z_diff']:.2f}) | "
                    f"Cluster Mean: {r['cluster_mean']:.2f} {u} vs. Others: {r['other_mean']:.2f} {u} ({t})\n"
                    f"     Question: \"{r['question']}\""
                )

for mode_col, mode_title in [
    ("cluster_orig", "ORIGINAL SCALED CLUSTERS (cluster_orig)"),
    ("cluster_pca_2d", "2D PCA CLUSTERS (cluster_pca_2d)"),]:
    if mode_col in merged_df.columns:
        print("\n" + "=" * 90)
        print(mode_title)
        print("=" * 90)
        summarize_cluster_features(merged_df, mode_col, top_n=5)