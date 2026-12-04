"""Merge the base (chronic disease), SAHIE, and ACS datasets into one table.

Output: merged_dataset/merged_state_health.csv, one row per state (50 states).
Join key: state name.

Each dataset is first reduced to one row per state:
  - Base: 7 health indicators (same as the base EDA), Crude Prevalence,
    Overall population, averaged over 2016-2020.
  - SAHIE: uninsured rate = NUI / (NIC + NUI) * 100 per year, averaged over
    2016-2020. Using a rate (not raw counts) also makes the result correct
    even though sahie_cleaned.csv currently double counts NIC and NUI.
  - ACS: the 10 selected features from eda_acs/acs_cleaned.csv.

DC is dropped by the inner join because the base dataset excludes it.

Run from the repo root: python scripts/merge_datasets.py
On Databricks, change the paths below to the Volume paths.
"""
import os
import zipfile

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE_ZIP = "data/chronic_2016_2020.zip"
BASE_CSV = "data/chronic_2016_2020.csv"
SAHIE_CSV = "eda_sahie/sahie_cleaned.csv"
ACS_CSV = "eda_acs/acs_cleaned.csv"
OUT_DIR = "merged_dataset"
OUT_CSV = os.path.join(OUT_DIR, "merged_state_health.csv")

NOT_STATES = ["Puerto Rico", "Virgin Islands", "District of Columbia", "Guam", "United States"]

# Same indicators as the base EDA (eda_advait.ipynb and eda_Saifullah.ipynb).
# question=None means average over every question in that topic.
BASE_INDICATORS = [
    ("Oral Health", "Visited dentist or dental clinic in the past year among adults", "dental_visits_pct"),
    ("Tobacco", "Current cigarette smoking among adults", "smoking_pct"),
    ("Asthma", "Current asthma among adults", "asthma_pct"),
    ("Alcohol", None, "alcohol_pct"),
    ("Diabetes", None, "diabetes_pct"),
    ("Mental Health", None, "mental_health_pct"),
    ("Immunization", None, "immunization_pct"),
]

spark = SparkSession.builder.appName("merge_datasets").getOrCreate()

# ---------- Base dataset ----------
if not os.path.exists(BASE_CSV):
    with zipfile.ZipFile(BASE_ZIP) as z:
        z.extract("chronic_2016_2020.csv", "data")

base = (spark.read.csv(BASE_CSV, header=True, inferSchema=True)
        .withColumn("DataValue", F.regexp_replace("DataValue", ",", "").cast("double"))
        .dropna(subset=["DataValue"])
        .dropDuplicates()
        .filter((F.col("YearStart") >= 2016) & (F.col("YearEnd") <= 2020))
        .filter(F.col("StratificationCategory1") == "Overall")
        .filter(F.col("DataValueType") == "Crude Prevalence")
        .filter(~F.col("LocationDesc").isin(NOT_STATES))
        .withColumn("state_name", F.trim("LocationDesc")))

base_state = None
for topic, question, alias in BASE_INDICATORS:
    rows = base.filter(F.col("Topic") == topic)
    if question:
        rows = rows.filter(F.col("Question") == question)
    ind = rows.groupBy("state_name").agg(F.round(F.avg("DataValue"), 2).alias(alias))
    base_state = ind if base_state is None else base_state.join(ind, "state_name", "outer")

# ---------- SAHIE ----------
sahie_state = (spark.read.csv(SAHIE_CSV, header=True, inferSchema=True)
               .withColumn("state_name", F.trim("state_name"))
               .withColumn("uninsured_pct", F.col("NUI") / (F.col("NIC") + F.col("NUI")) * 100)
               .groupBy("state_name")
               .agg(F.round(F.avg("uninsured_pct"), 2).alias("uninsured_pct")))

# ---------- ACS ----------
acs_state = (spark.read.csv(ACS_CSV, header=True, inferSchema=True)
             .withColumn("statefips", F.lpad(F.col("statefips").cast("string"), 2, "0"))
             .withColumn("state_name", F.trim("state_name")))

# ---------- Merge ----------
merged = (acs_state
          .join(base_state, "state_name", "inner")
          .join(sahie_state, "state_name", "inner")
          .orderBy("state_name"))

key_cols = ["statefips", "state_abbr", "state_name"]
merged = merged.select(*key_cols, *[c for c in merged.columns if c not in key_cols])

# ---------- Checks ----------
n = merged.count()
print("Rows per input:", base_state.count(), "base,", sahie_state.count(), "SAHIE,",
      acs_state.count(), "ACS ->", n, "merged")
assert n == 50, f"expected 50 states, got {n}"
nulls = merged.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in merged.columns]).first().asDict()
assert not any(nulls.values()), f"null values: {nulls}"

os.makedirs(OUT_DIR, exist_ok=True)
merged.toPandas().to_csv(OUT_CSV, index=False)
print(f"Saved {n} rows x {len(merged.columns)} columns to {OUT_CSV}")
spark.stop()
