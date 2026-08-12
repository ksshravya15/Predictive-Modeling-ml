import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def preprocess_data(df):

    df = df.copy()

    # Fill missing Age values
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Fill missing Embarked values
    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode()[0]
    )

    # Drop Cabin because it contains too many missing values
    df = df.drop(columns=["Cabin"], errors="ignore")

    # Convert categorical columns into numbers
    df = pd.get_dummies(
        df,
        columns=["Sex", "Embarked"],
        drop_first=True
    )

    # Features
    X = df.drop(
        columns=[
            "Survived",
            "Name",
            "Ticket",
            "PassengerId"
        ],
        errors="ignore"
    )

    # Target
    y = df["Survived"]

    return X, y