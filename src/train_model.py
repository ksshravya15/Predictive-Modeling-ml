from pathlib import Path

import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from data_preprocessing import load_data, preprocess_data


# Get project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "train.csv"

# Model output path
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"


# Load dataset
print("Loading dataset...")

df = load_data(DATA_PATH)

print("Dataset loaded successfully!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# Preprocess data
X, y = preprocess_data(df)

print("Data preprocessing completed!")


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# Train model
print("Training Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")


# Create models folder if it doesn't exist
MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# Save model
joblib.dump(model, MODEL_PATH)

print("Model saved successfully!")
print("Saved at:", MODEL_PATH)