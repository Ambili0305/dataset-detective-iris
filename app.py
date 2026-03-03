import pandas as pd
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df["species"] = iris.target

print("----- Top 5 Rows -----")
print(df.head())

print("\n----- Highest Value in Each Numeric Column -----")
print(df.max(numeric_only=True))

print("\n----- Missing Values Count -----")
print(df.isnull().sum())

print("\n----- Statistical Summary -----")
print(df.describe())