
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load cleaned dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "cleaned_churn.csv"

df = pd.read_csv(DATA_PATH)

# 1. Churn distribution
churn_counts = df["Churn"].value_counts()

plt.figure(figsize=(6, 4))
churn_counts.plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 2. Monthly charges by churn
plt.figure(figsize=(7, 4))
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges by Churn")
plt.suptitle("")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.show()

# 3. Tenure by churn
plt.figure(figsize=(7, 4))
df.boxplot(column="tenure", by="Churn")
plt.title("Customer Tenure by Churn")
plt.suptitle("")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.show()

print("EDA completed!")
print("\nAverage monthly charges by churn:")
print(df.groupby("Churn")["MonthlyCharges"].mean())
