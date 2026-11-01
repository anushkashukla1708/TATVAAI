def classify_snack(nutrients, goal):

    reasons = []
    scores = []

    # Check if essential information is missing
    if goal == "Protein-rich snack":
        required = ["protein_g"]
    elif goal == "Higher-fiber snack":
        required = ["fiber_g"]
    elif goal == "Lower added sugar":
        required = ["added_sugar_g"]
    elif goal == "Understand calorie intake":
        required = ["calories"]
    else:
        required = ["calories", "protein_g", "sugar_g"]

    missing = [
        key for key in required
        if nutrients.get(key) is None
    ]

    if missing:
        return {
            "status": "insufficient_data",
            "classification": "More information needed",
            "utility_score": 0,
            "explanation": (
                "Some required nutrients were not detected. "
                "Please verify the label before classification."
            ),
            "reasons": [
                "Missing values: " + ", ".join(missing)
            ]
        }

    # A prototype scoring function.
    # These thresholds are illustrative, not medical guidelines.
    def clamp(value):
        return max(0, min(100, value))

    protein = nutrients.get("protein_g")
    sugar = nutrients.get("sugar_g")
    added_sugar = nutrients.get("added_sugar_g")
    fiber = nutrients.get("fiber_g")
    saturated_fat = nutrients.get("saturated_fat_g")
    sodium = nutrients.get("sodium_mg")
    calories = nutrients.get("calories")

    if goal == "Protein-rich snack":

        score = clamp(protein * 10)
        scores.append(score)

        reasons.append(
            f"Protein contribution: {protein:g} g per serving."
        )

        if protein < 5:
            reasons.append(
                "This serving provides a relatively small amount "
                "of protein for a protein-focused snack."
            )

    elif goal == "Higher-fiber snack":

        score = clamp(fiber * 20)
        scores.append(score)

        reasons.append(
            f"Fiber contribution: {fiber:g} g per serving."
        )

    elif goal == "Lower added sugar":

        sugar_value = added_sugar

        if sugar_value is None:
            sugar_value = sugar

        if sugar_value is None:
            return {
                "status": "insufficient_data",
                "classification": "More information needed",
                "utility_score": 0,
                "explanation": (
                    "Added sugar and total sugar could not be "
                    "verified from the label."
                ),
                "reasons": [
                    "Please check the sugar information manually."
                ]
            }

        score = clamp(100 - sugar_value * 5)
        scores.append(score)

        reasons.append(
            f"Sugar contribution: {sugar_value:g} g per serving."
        )

    elif goal == "Understand calorie intake":

        return {
            "status": "success",
            "classification": "Calorie information available",
            "utility_score": 50,
            "explanation": (
                f"This serving contains {calories:g} kcal. "
                "Calories alone do not determine whether a food "
                "is healthy or suitable."
            ),
            "reasons": [
                "Compare the serving size with the package.",
                "Consider the food's other nutrients as well."
            ]
        }

    else:

        # Balanced nutrition: combine available indicators.
        if protein is not None:
            scores.append(clamp(protein * 10))
            reasons.append(f"Protein: {protein:g} g per serving.")

        if fiber is not None:
            scores.append(clamp(fiber * 20))
            reasons.append(f"Fiber: {fiber:g} g per serving.")

        sugar_value = (
            added_sugar if added_sugar is not None else sugar
        )

        if sugar_value is not None:
            scores.append(clamp(100 - sugar_value * 5))
            reasons.append(
                f"Sugar: {sugar_value:g} g per serving."
            )

        if saturated_fat is not None:
            scores.append(
                clamp(100 - saturated_fat * 10)
            )
            reasons.append(
                f"Saturated fat: {saturated_fat:g} g per serving."
            )

        if sodium is not None:
            scores.append(
                clamp(100 - sodium / 5)
            )
            reasons.append(
                f"Sodium: {sodium:g} mg per serving."
            )

        if not scores:
            return {
                "status": "insufficient_data",
                "classification": "More information needed",
                "utility_score": 0,
                "explanation": "No usable nutrient values were found.",
                "reasons": ["Verify the nutrition label."]
            }

    utility = round(sum(scores) / len(scores))

    if utility >= 70:
        classification = "More aligned with your selected goal"
    elif utility >= 40:
        classification = "Moderately aligned with your selected goal"
    else:
        classification = "Less aligned with your selected goal"

    return {
        "status": "success",
        "classification": classification,
        "utility_score": utility,
        "explanation": (
            "This preliminary score compares the available "
            "nutritional values with illustrative goal-specific "
            "rules. It is not a validated health rating."
        ),
        "reasons": reasons
    }