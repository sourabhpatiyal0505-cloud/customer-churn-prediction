
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# Remove rows with missing values
df.dropna(inplace=True)

# Convert target column into numbers
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Save cleaned dataset
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_churn.csv"
df.to_csv(OUTPUT_PATH, index=False)

print("\nData cleaning completed!")
print("Final dataset shape:", df.shape)
print("Cleaned file saved at:", OUTPUT_PATH)
