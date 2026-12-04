"""Clean the ACS 2016-2020 dataset into one row per state, ready to merge.

Output: eda_acs/acs_cleaned.csv (50 states + DC, 10 selected features)
Join key: state_name (matches LocationDesc in the base dataset and
state_name in eda_sahie/sahie_cleaned.csv). statefips and state_abbr are
kept as extra keys.

Run from the repo root: python scripts/clean_acs.py
"""
import pandas as pd

RAW = "data/ACS_2016_2020.csv"
OUT = "eda_acs/acs_cleaned.csv"

FEATURES = {
    "B19013EST1": "median_household_income",
    "B17021EST2_PCT": "poverty_pct",
    "B23001_UE_PCT": "unemployment_pct",
    "B19001_GT150_PCT": "income_150k_plus_pct",
    "B08013_AVG_TTW": "avg_commute_min",
    "B08303_60PLUS_TTW_PCT": "commute_60plus_pct",
    "B25014_CROWD_PCT": "crowded_housing_pct",
    "B25106_CB_PCT": "housing_cost_burden_pct",
    "C24010_SERVICE_PCT": "service_jobs_pct",
    "C24010_MPRO_PCT": "mgmt_prof_jobs_pct",
}

acs = pd.read_csv(RAW)

acs = acs[acs["NAME"] != "Puerto Rico"]  # other datasets are states + DC

acs = acs.rename(columns={"GEOID": "statefips", "STUSAB": "state_abbr",
                          "NAME": "state_name", **FEATURES})
acs["state_name"] = acs["state_name"].str.strip()
acs["statefips"] = acs["statefips"].astype(int).astype(str).str.zfill(2)

acs = (acs[["statefips", "state_abbr", "state_name", *FEATURES.values()]]
       .sort_values("state_name")
       .reset_index(drop=True))

assert len(acs) == 51 and acs["state_name"].is_unique
assert acs.notna().all().all()

acs.to_csv(OUT, index=False)
print(f"Saved {len(acs)} rows x {acs.shape[1]} columns to {OUT}")
