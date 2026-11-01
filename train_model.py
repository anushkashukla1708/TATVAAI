
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Dataset and model paths
DATA_PATH = "data/nutrition_dataset.csv"
MODEL_PATH = "models/food_classifier.pkl"
REPORT_PATH = "models/evaluation.json"


# Features used for training
FEATURES = [
    "energy-kcal_100g",
    "proteins_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fat_100g",
    "saturated-fat_100g",
    "fiber_100g",
    "sodium_mg_100g"
]

TARGET = "nutriscore_grade"


def main():

    # Check whether the dataset exists
    if not os.path.exists(DATA_PATH):
        print("ERROR: Dataset not found!")
        print("Place nutrition_dataset.csv inside the data folder.")
        return

    # Read dataset
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Required original dataset columns
    required_columns = [
        "energy-kcal_100g",
        "proteins_100g",
        "carbohydrates_100g",
        "sugars_100g",
        "fat_100g",
        "saturated-fat_100g",
        "fiber_100g",
        "sodium_100g",
        "nutriscore_grade"
    ]

    # Check missing columns
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        print("ERROR: Missing columns:", missing)
        return

    # Convert nutrient columns to numbers
    for col in required_columns[:-1]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Clean Nutri-Score labels
    df[TARGET] = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Keep valid grades
    df = df[
        df[TARGET].isin(["a", "b", "c", "d", "e"])
    ].copy()

    # Open Food Facts sodium_100g is in grams per 100 g.
    # Convert it to milligrams per 100 g.
    df["sodium_mg_100g"] = df["sodium_100g"] * 1000

    # Remove rows with missing feature values
    df = df.dropna(
        subset=FEATURES + [TARGET]
    )

    if len(df) < 50:
        print("ERROR: Not enough valid training rows.")
        print("Please use at least 50 valid labelled products.")
        return

    # Separate features and target
    X = df[FEATURES]
    y = df[TARGET]

    # Check that every grade has enough samples
    if y.value_counts().min() < 2:
        print("ERROR: Some grades have fewer than 2 samples.")
        print("Use a larger dataset with more grade examples.")
        return

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    # Train the model
    print("Training model...")
    model.fit(X_train, y_train)

    # Test the model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    # Create models folder
    os.makedirs("models", exist_ok=True)

    # Save trained model and feature names
    joblib.dump(
        {
            "model": model,
            "features": FEATURES
        },
        MODEL_PATH
    )

    # Save evaluation report
    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "accuracy": accuracy,
                "rows_used": len(df),
                "classification_report": report
            },
            file,
            indent=2
        )

    print("\nMODEL TRAINING COMPLETED!")
    print("-------------------------")
    print("Rows used:", len(df))
    print("Test accuracy:", round(accuracy * 100, 2), "%")
    print("Model saved:", MODEL_PATH)
    print("Report saved:", REPORT_PATH)

    print("\nNote:")
    print(
        "This model learns to predict existing Nutri-Score grades."
    )


if __name__ == "__main__":
    main()
