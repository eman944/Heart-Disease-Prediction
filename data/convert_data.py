
import pandas as pd

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

df = pd.read_csv(
    "data/processed.cleveland.data",
    header=None,
    names=columns,
    na_values="?"
)

df.to_csv("data/heart_disease.csv", index=False)

print("CSV file created successfully!")
print(df.head())
print("Shape:", df.shape)
print("Missing values:")
print(df.isnull().sum())
