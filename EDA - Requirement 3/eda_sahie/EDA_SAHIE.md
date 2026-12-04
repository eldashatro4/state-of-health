## Data Cleaning
The original dataset is a CSV file downloaded from https://www.census.gov/programs-surveys/sahie.html. The dataset includes information about health insurance estimates from 2016 -2020 by both county and state.

The source file in data/sahie_combined.csv contains health insurance populatio estimates across years, geographic areas and demographic categories such as gender, race, and age. The objective was to understand the distribution of insured and uninsured population counts.

The final goal after exploring some of the various features within the dataset was to prepare a cleaned dataset that contains one observation per state and year for integration with other data sources.


## Feature Selection and Descriptive Statistics
Initially, the different demographic features were explored such as age, gender, race and income. However, categorical data would not be included within the final cleaned dataset as it is not possible to "average" categorical data over states and years. Although this data can be important to take into account, it is not relevant to our goal.

Therefore, the two main numerical features that were explored and kept within the final cleaned dataset was NIC and NUI. NIC is the total number of insured individuals within a certain range, whereas NUI is the total number of uninsured individuals within a certain range. 

The following tables describe the summary statistics for NIC and NUI:
![NIC Summary Statistics](./summary_stats_NIC.csv)
![NUI Summary Statistics](./summary_stats_NUI.csv)

## Key Observations
Initially, visualiztions were difficult to interpret because of differences in population counts. A log transformation was applied only for visualization purposes. 

Histograms:
![NIC Histogram](./log_dist_NIC.png)
![NUI Histogram](./log_dist_NUI.png)

After applying logarithmic transformations, the distributions of NIC (number insured) and NUI (number uninsured) appeared approximately symmetric and centered, resembling a normal distribution. This suggests that most observations are concentrated around the middle of the log-transformed values, with fewer observations at the extremes.

Box Plots:
![NIC Box Plot](./box_plot_NIC.png)
![NUI Box Plot](./box_plot_NUI.png)

The box plots revealed several potential outliers in both NIC and NUI, including a few unusually low values and a larger number of unusually high values. These extreme observations may reflect differences in population sizes across states and demographic groups. Further outlier detection using the IQR method will help identify and evaluate these values.

Scatter Plot:
![NIC vs NUI Scatter Plot](./log_NIC_vs_NUI.png)

The scatter plot showed a clear positive relationship between NIC and NUI, with the points following an upward, somewhat curved pattern. This suggests that observations with larger insured populations generally also have larger uninsured populations. However, this relationship may be influenced by differences in overall population size rather than insurance coverage rates.


Overall Takeaway:
While NIC and NUI appear positively associated, potential outliers and population-size differences should be considered during further analysis.

## Outlier Detection
The Interquartile Range (IQR) method was applied to NIC (number insured) and NUI (number uninsured) to identify potential outliers. Values falling below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR were classified as potential outliers.

The analysis identified **233,055 outliers in NIC** and **230,414 outliers in NUI**. These findings indicate substantial variation in population counts across the dataset and are consistent with the extreme values observed in the box plots.

The detected outliers will be retained because NIC and NUI represent population estimates that naturally vary across states and demographic groups. Removing or capping these values could distort the data and eliminate legitimate population differences.

No automatic outlier removal or capping was performed. The original numerical values were preserved. During data cleaning and preprocessing, the dataset will be filtered to the overall demographic categories to create one observation per state and year. Any invalid population counts will be investigated separately.

## Work Division
For the SAHIE dataset, Aashika worked on the data cleaning, exploration and visualizations.

## Spark Execution DAGs
Below are screenshots of Spark execution DAGs from the notebooks in which the exploratory data analysis code was executed for the SAHIE dataset on Databricks.
![Data Cleaning DAG](./dag_eda.png)
![Outlier Detection DAG](./dag_outlier.png)