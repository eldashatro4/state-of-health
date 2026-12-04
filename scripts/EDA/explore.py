# Databricks notebook source
import pandas as pd

# COMMAND ----------

df = pd.read_csv('../adhoc/base_cdi.csv')

# COMMAND ----------

df.columns

# COMMAND ----------

df.isna().sum()

# COMMAND ----------

df['Topic'].value_counts()

# COMMAND ----------

df.head()

# COMMAND ----------

