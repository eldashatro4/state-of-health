## Research Question & Methodology
In this experiment, we were interested in understanding the contributing factors to the average mentally unhealthy days in adults across every state. To this end, we decided to use linear regression and random forests, because they are both interpretable models that will allow us to understand which features explain the average mentally unhealthy days best. These models are also both implemented in Pyspark allowing for faster computation speeds on Databricks as opposed to models implemented in other libraries.

This approach is well suited to the research question, because both models are standard ways to perform statistical analysis on a dataset. Regression analysis, in particular, is an important method for deriving statistically accurate conclusions and for understanding the relationships between features and target variables.

## Experimental Setup and Results
Both the linear regression model and the random forest were implemented using PySpark's native regression library. Because we were training models in order to do a statistical analysis of the dataset's most important features, we did not split the dataset. The metrics used to determine whether a feature was statistically significant in linear regression were the p-values generated from the model summary. If a p-value is <0.05, the feature is significant, whereas for the random forest, significance was determined with feature importance and feature importance rank.

After a few iterations with different combinations of features, I settled on using housing cost burden rate, overcrowded housing unit rate, unemployment rate, and management and professional jobs rate for linear regression. The random forest used management and professional jobs rate, poverty rate, unemployment rate, median household income, commute over an hour rate, and housing cost burden rate. Both of these feature sets were subsets of the merged feature dataset, and the specific features were chosen  based on what maximized the R^2 of a given model while still being statistically significant.

The linear regression model had an R^2 of 0.6739, and the random forest had an R^2 of 0.7780. The results for each model based on the specified metric is showed in the below tables, with linear regression being the first table and random forest being the second:

| Feature | P-value |
| --- | --- |
| Housing Cost Burden % | 0.0372 |
| Overcrowded Housing Unit % | 0.0017 |
| Unemployment % | 0.0008 |
| Mgmt and Prof. Jobs % | 2.712e-07 |

| Feature | Feature Importance |
| --- | --- |
| Mgmt and Prof. Jobs % | 0.2543 |
| Poverty % | 0.2217 |
| Median Household Income | 0.2213 |
| Unemployment % | 0.1520 |
| 1+ Hour Commute % | 0.0969 |
| Housing Cost Burden % | 0.0539 |

Visualizations for both models are in the section below.

## Visualizations

![Lin Reg 1](./lin_reg_p_val.png)
![Lin Reg 2](./lin_reg_pred_v_actual.png)
![Rand Forest](./rand_forest_importance.png)

## Conclusion
In both models, management and professional jobs rate was the most significant feature, and this makes sense as having a job in such fields typically means a higher chance of having health insurance that covers mental health care. Having mental health care makes one more aware of and more willing to take measures for mentally unhealthy days. Economic features generally seemed to be more significant than housing features as unemployment rate was quite significant in linear regression and poverty rate was quite significant in the random tree. Further work to explain average mentally unhealthy days could be done by adding more features or using different models.

## Databricks DAGs
Linear Regression DAG:
![Lin Reg DAG](./lin_reg_dag_advait.png)

Random Forest DAG:
![Random Forest DAG](./rand_forest_dag_advait.png)