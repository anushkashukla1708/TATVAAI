
import joblib
import pandas as pd


MODEL_PATH = "models/food_classifier.pkl"


def predict_grade(nutrition):

    # Load trained model
    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    features = saved_data["features"]

    # Create input row
    row = {}

    for feature in features:

        if feature not in nutrition:
            raise ValueError(
                "Missing nutrition value: " + feature
            )

        row[feature] = nutrition[feature]

    # Convert input into a DataFrame
    X = pd.DataFrame(
        [row],
        columns=features
    )

    # Predict grade
    prediction = model.predict(X)[0]

    # Get probabilities for each grade
    probabilities = {}

    if hasattr(model, "predict_proba"):

        values = model.predict_proba(X)[0]

        for grade, probability in zip(
            model.classes_,
            values
        ):

            probabilities[str(grade)] = round(
                float(probability) * 100,
                2
            )

    return prediction, probabilities


if __name__ == "__main__":

    # Example nutrition values PER 100 GRAMS.
    # Replace these with values from a real product.
    sample_food = {

        "energy-kcal_100g": 498,

        "proteins_100g": 4.4,

        "carbohydrates_100g": 68.6,

        "sugars_100g": 51.9,

        "fat_100g": 22.9,

        "saturated-fat_100g": 8.6,

        "fiber_100g": 0,

        # Sodium must be in milligrams per 100 g.
        "sodium_mg_100g": 8.3
    }

    try:

        grade, probabilities = predict_grade(
            sample_food
        )

        print("\nPREDICTION RESULT")
        print("-----------------")
        print("Predicted Nutri-Score grade:", grade)

        print("\nModel probabilities:")

        for label, probability in probabilities.items():

            print(
                label.upper(),
                ":",
                probability,
                "%"
            )

    except FileNotFoundError:

        print("Trained model not found.")
        print("Run python train_model.py first.")

    except Exception as error:

        print("Error:", error)
