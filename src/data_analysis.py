import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/ai4i2020.csv")

print("MAINTAINAI - DATA ANALYSIS")
print("=" * 50)

print("\nFirst five records:")
print(df.head())

print("\nDataset dimensions:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nMachine failure distribution:")
print(df["Machine failure"].value_counts())

print("\nMachine failure percentage:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nIndividual failure type counts:")
print(df[failure_types].sum())

sns.countplot(data=df, x="Machine failure")

plt.title("Machine Failure Distribution")
plt.xlabel("Failure Status")
plt.ylabel("Number of Observations")

plt.tight_layout()
plt.show()

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

correlation = df[sensor_columns].corr()

print("\nCorrelation matrix:")
print(correlation)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Sensor Correlation Matrix")
plt.tight_layout()
plt.show()