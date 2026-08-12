from pathlib import Path

import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from data_preprocessing import load_data, preprocess_data


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_PATH = BASE_DIR / "data" / "train.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
OUTPUT_DIR = BASE_DIR / "output"

# Create output folder
OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Load dataset
print("Loading dataset...")

df = load_data(DATA_PATH)

# Preprocess
X, y = preprocess_data(df)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Load trained model
print("Loading trained model...")

model = joblib.load(MODEL_PATH)


# Predictions
print("Making predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print()
print("==============================")
print("MODEL EVALUATION")
print("==============================")

print(f"Accuracy: {accuracy:.4f}")
print(f"Accuracy: {accuracy * 100:.2f}%")


# Classification Report
print()
print("Classification Report:")
print(classification_report(y_test, y_pred))


# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Did Not Survive", "Survived"]
)

disp.plot()

plt.title("Random Forest - Confusion Matrix")

plt.tight_layout()

confusion_path = OUTPUT_DIR / "confusion_matrix.png"

plt.savefig(confusion_path)

plt.show()

print("Confusion matrix saved at:")
print(confusion_path)


# ==============================
# ROC CURVE
# ==============================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob
)

roc_auc = auc(fpr, tpr)

plt.figure()

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Random Forest - ROC Curve")

plt.legend()

plt.tight_layout()

roc_path = OUTPUT_DIR / "roc_curve.png"

plt.savefig(roc_path)

plt.show()

print()
print(f"ROC-AUC Score: {roc_auc:.4f}")

print("ROC curve saved at:")
print(roc_path)

print()
print("Evaluation completed successfully!")

# ==============================
# FEATURE IMPORTANCE
# ==============================

feature_importance = model.feature_importances_

feature_names = X.columns

importance_df = (
    __import__("pandas")
    .DataFrame({
        "Feature": feature_names,
        "Importance": feature_importance
    })
    .sort_values(
        by="Importance",
        ascending=False
    )
)

print()
print("Feature Importance:")
print(importance_df)


plt.figure(figsize=(8, 5))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")

plt.ylabel("Feature")

plt.title("Random Forest - Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

feature_path = OUTPUT_DIR / "feature_importance.png"

plt.savefig(feature_path)

plt.show()

print()
print("Feature importance saved at:")
print(feature_path)