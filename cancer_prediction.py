"""
Breast Cancer Prediction using Machine Learning
------------------------------------------------
Goal: Predict whether a tumor is Malignant (cancerous) or Benign (non-cancerous)
based on measurements taken from cell nuclei in a biopsy sample.

Dataset: Breast Cancer Wisconsin (Diagnostic) Dataset — built into scikit-learn.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # so plots save to file instead of needing a display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# -----------------------------
# STEP 1: Load the dataset
# -----------------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target  # 0 = malignant, 1 = benign

print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nTarget value counts (0=malignant, 1=benign):\n", df["target"].value_counts())

# -----------------------------
# STEP 2: Check for missing values
# -----------------------------
print("\nMissing values in dataset:", df.isnull().sum().sum())

# -----------------------------
# STEP 3: Split features (X) and target (y)
# -----------------------------
X = df.drop("target", axis=1)
y = df["target"]

# -----------------------------
# STEP 4: Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# -----------------------------
# STEP 5: Feature scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# STEP 6: Train the model
# -----------------------------
model = LogisticRegression(max_iter=5000)
model.fit(X_train_scaled, y_train)

# -----------------------------
# STEP 7: Make predictions
# -----------------------------
y_pred = model.predict(X_test_scaled)

# -----------------------------
# STEP 8: Evaluate the model
# -----------------------------
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc*100:.2f}%")

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

# Save confusion matrix as an image
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Malignant", "Benign"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - Breast Cancer Prediction")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
print("\nSaved confusion_matrix.png")

# -----------------------------
# STEP 9: Feature importance (which measurements matter most)
# -----------------------------
importance = pd.Series(model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("\nTop 10 most influential features:\n", importance.head(10))

plt.figure(figsize=(8, 6))
importance.head(10).plot(kind="barh", color="teal")
plt.title("Top 10 Most Influential Features")
plt.xlabel("Coefficient value (impact on prediction)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", bbox_inches="tight")
print("Saved feature_importance.png")
