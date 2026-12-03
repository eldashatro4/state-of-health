'''
Note: You will need to add pandas, matplotlib, numpy, and seaborn to your libraries in the notebook.
You may need to install seaborn with %pip install seaborn and then %restart_python.

I recommend keeping the two plots in different cells. You may also have to rename labels and such depending on your target
variable and features.
'''

imp_df = pd.DataFrame({
    "feature": feature_cols,
    "abs_t": np.abs(model.summary.tValues[:-1]),
    "p_value": model.summary.pValues[:-1],
}).sort_values("abs_t", ascending=True)

pred_pdf = model.transform(assembled_df).select("label", "prediction").toPandas()

# Separate Plot 1: Feature Importance via Seaborn barplot
sns.set_theme(style='darkgrid')

plt.figure(figsize=(9, 5))
sns.barplot(
    data=imp_df,
    x="abs_t",
    y="feature",
    dodge=False
)
plt.axvline(
    2.01,
    color="crimson",
    linestyle="--",
    linewidth=1.2,
    label="Approx. p = 0.05 cutoff",
)
plt.title("Feature Importance by |t-Statistic|")
plt.xlabel("|t-Value|")
plt.ylabel("")
plt.legend(title="Significance", loc="lower right")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7.5, 6))
sns.regplot(
    data=pred_pdf,
    x="label",
    y="prediction",
    scatter_kws={"s": 55, "edgecolor": "white", "alpha": 0.85},
    line_kws={"linewidth": 1.6},
    label=f"R² = {model.summary.r2:.3f}",
)
min_val = min(pred_pdf["label"].min(), pred_pdf["prediction"].min())
max_val = max(pred_pdf["label"].max(), pred_pdf["prediction"].max())
plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    linestyle="--",
    color="gray",
    label="Ideal Fit",
)
plt.title("Predicted vs. Actual Avg Mental Health Days")
plt.xlabel("Actual Avg Mental Health Days")
plt.ylabel("Predicted Avg Mental Health Days")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()