
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned dataset and saved model
df = pd.read_csv(BASE_DIR / "data" / "cleaned_churn.csv")
model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")

X = df.drop("Churn", axis=1)
y = df["Churn"]

# Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Predictions
predictions = model.predict(X_test)

# Classification report
print("Classification Report:")
print(classification_report(y_test, predictions))

# Confusion matrix
cm = confusion_matrix(y_test, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot()
plt.title("Customer Churn Confusion Matrix")
plt.tight_layout()
plt.show()

print("Model evaluation completed!")
