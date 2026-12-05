## Data Cleaning
The ACS dataset is the American Community Survey 2016-2020 5-year estimates at the state level (`data/ACS_2016_2020.csv`). Each row is one state and the columns are census estimates for income, poverty, employment, commuting, housing, and occupation, along with some map/geometry columns. The raw file has 52 rows (50 states, DC, and Puerto Rico) and 144 columns.

The cleaning was performed on Databricks using Spark and the code can be found in `acs_eda.ipynb` (also exported as `scripts/EDA/acs_eda.py`). We checked for:
- **Missing values:** none in any column.
- **Duplicates:** no duplicate rows and no duplicate GEOIDs.
- **Formatting:** no state names with extra spaces, and every state abbreviation is exactly 2 letters.
- **Invalid percentages:** no `_PCT` column has values below 0 or above 100.

Since the data was already clean, the only changes we made were:
- Dropped `OBJECTID_1`, `Shape__Area`, and `Shape__Length`, which are map/ID columns not needed for analysis.
- Removed Puerto Rico so the dataset matches the other datasets (50 states + DC), leaving 51 rows.
- Renamed `GEOID` to `statefips` and `STUSAB` to `state_abbr` so it can be joined with the chronic disease and SAHIE datasets.
- Renamed the census codes for the selected features to readable names (below).

## Feature Selection and Descriptive Statistics

Out of the 144 columns, we selected 10 socioeconomic features that we expect to be related to health outcomes:

| Feature | ACS Column | Description |
| --- | --- | --- |
| median_household_income | B19013EST1 | Median household income ($) |
| poverty_pct | B17021EST2_PCT | % of people below the poverty line |
| unemployment_pct | B23001_UE_PCT | % unemployed |
| income_150k_plus_pct | B19001_GT150_PCT | % of households earning $150K+ |
| avg_commute_min | B08013_AVG_TTW | Average travel time to work (minutes) |
| commute_60plus_pct | B08303_60PLUS_TTW_PCT | % of workers commuting 60+ minutes |
| crowded_housing_pct | B25014_CROWD_PCT | % of homes with more than 1 person per room |
| housing_cost_burden_pct | B25106_CB_PCT | % of households spending 30%+ of income on housing |
| service_jobs_pct | C24010_SERVICE_PCT | % of workers in service jobs |
| mgmt_prof_jobs_pct | C24010_MPRO_PCT | % of workers in management/professional jobs |

The following table shows the summary statistics for each selected feature (n = 51):

| Statistic | Median Income ($) | Poverty % | Unemployment % | $150K+ % | Avg Commute (min) | 60+ min Commute % | Crowded Housing % | Cost Burden % | Service Jobs % | Mgmt/Prof Jobs % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mean | 65,045 | 12.60 | 5.14 | 14.16 | 24.84 | 7.53 | 2.70 | 28.39 | 10.33 | 25.52 |
| Std Dev | 11,052 | 2.72 | 1.04 | 5.40 | 3.91 | 3.28 | 1.57 | 4.54 | 0.79 | 4.08 |
| Minimum | 46,511 (MS) | 7.42 (NH) | 3.10 (ND) | 7.04 (WV) | 17.26 (SD) | 3.10 (SD) | 1.30 (WV) | 20.94 (WV) | 8.09 (DC) | 18.62 (MS) |
| First Quartile | 57,497 | 10.45 | 4.30 | 10.19 | 22.46 | 5.29 | 1.83 | 24.99 | 9.96 | 23.66 |
| Median | 63,015 | 12.36 | 5.30 | 12.08 | 25.14 | 6.61 | 2.17 | 27.28 | 10.15 | 24.84 |
| Third Quartile | 73,790 | 14.17 | 5.81 | 17.51 | 27.10 | 9.21 | 3.11 | 31.50 | 10.80 | 27.08 |
| Maximum | 90,842 (DC) | 19.58 (MS) | 7.18 (AK) | 30.09 (DC) | 33.49 (NY) | 17.97 (NY) | 8.69 (HI) | 40.12 (CA) | 13.14 (NV) | 45.78 (DC) |
| Skewness | 0.51 | 0.63 | 0.00 | 1.05 | 0.02 | 1.27 | 2.37 | 0.66 | 0.58 | 2.50 |

To see the shape of each distribution we plotted histograms with the median marked:

![Histograms](./acs_histograms.png)

Unemployment and average commute time are close to symmetric. Most of the other features are right-skewed, especially crowded housing (2.37) and management/professional jobs (2.50). In both cases a few states (DC, HI, CA) sit far above the rest. The features are also on very different scales (income is in tens of thousands of dollars while most others are percentages), so they need to be standardized before modeling.

## Key Observations and Outlier Detection

To find outliers we standardized every feature into z-scores and plotted them as box plots, so that all features can be compared on the same axis:

![Boxplots](./acs_boxplots.png)

We flagged a state as an outlier if it fell outside the $1.5 \times \text{IQR}$ range or had $|z| > 3$:

| Feature | Outlier States (value, z-score) |
| --- | --- |
| income_150k_plus_pct | DC (30.1%, z = 2.95) |
| commute_60plus_pct | NY (18.0%, z = 3.18), NJ (15.8%, z = 2.52), MD (15.6%, z = 2.47) |
| crowded_housing_pct | HI (8.7%, z = 3.81), CA (8.2%, z = 3.50), AK (6.5%, z = 2.40), NY (5.1%, z = 1.50) |
| service_jobs_pct | NV (13.1%, z = 3.54), DC (8.1%, z = -2.82) |
| mgmt_prof_jobs_pct | DC (45.8%, z = 4.97) |

These outliers have clear real-world explanations. The New York metro area (NY, NJ, MD) has long commutes, HI, CA, and AK have high housing costs that lead to crowding, NV's economy depends on tourism and service jobs, and DC is a single city full of professional jobs rather than a full state. **We kept all of them.** They are real values, not errors, and with only 51 rows removing them would throw away real variation that could help explain health outcomes. Instead, we handle the differences in scale by using z-scores.

We then looked at how the features relate to each other with a correlation heatmap:

![Correlation](./acs_correlation.png)

The main relationships are:
- **Income, % earning $150K+, and % professional jobs are highly correlated** (r = 0.80 to 0.96). These are mostly measuring the same thing (state wealth).
- **Average commute and % of 60+ minute commutes are nearly the same signal** (r = 0.91).
- **Housing cost burden goes up with income** (r = 0.65) and with % earning $150K+ (r = 0.74). Wealthier states also have more expensive housing.
- **Unemployment tracks poverty** (r = 0.58) but has almost no relationship with income (r = -0.04).
- **Service jobs and professional jobs are negatively related** (r = -0.62).

Since several features are strongly correlated, they carry overlapping information. This is a good reason to use SVD/PCA to reduce the features to a smaller set of uncorrelated components before clustering and regression.

The strongest relationship involving poverty is with income, so we plotted them against each other:

![Income vs Poverty](./acs_income_vs_poverty.png)

As expected, states with higher median income have lower poverty rates (r = -0.72). Mississippi has the lowest income and highest poverty, while MD, NJ, and NH are at the high income, low poverty end. The relationship is not perfect though. DC has the highest median income of all (\$90,842) but an above-average poverty rate (15.5%), and CA has a high income but an average poverty rate (12.6%). This suggests large income inequality within those places.

## Output
After cleaning and EDA, we saved three tables on Databricks for the next stages of the project:
- `acs_clean`: the full cleaned dataset (51 rows, Puerto Rico and map columns removed, columns renamed).
- `acs_selected`: only the 10 selected features plus `statefips`, `state_abbr`, and `state_name`.
- `acs_scaled`: the 10 selected features standardized into z-scores, ready for SVD, K-means, and regression.

For merging with the other datasets, the selected features are also saved in the repo as `acs_cleaned.csv` (created by `clean_acs.py`). It has one row per state (50 states + DC), and `state_name` is the join key. It matches `LocationDesc` in the base dataset and `state_name` in `../eda_sahie/sahie_cleaned.csv` exactly. `statefips` (2-digit, zero-padded) and `state_abbr` are kept as extra keys.

## Work Division

For the ACS dataset, Elda completed the data cleaning, feature selection, descriptive statistics, outlier detection, and visualizations.
