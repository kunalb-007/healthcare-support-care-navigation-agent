"""Deterministic BMI calculation tool."""

import math
from pydantic import BaseModel, Field, field_validator


class BMIInput(BaseModel):
    weight_kg: float = Field(..., gt=0)
    height_cm: float = Field(..., gt=0)

    @field_validator("weight_kg", "height_cm", mode="before")
    @classmethod
    def must_be_finite(cls, v: float) -> float:
        if not math.isfinite(float(v)):
            raise ValueError("Value must be a finite number.")
        return v


def calculate_bmi(weight_kg: float, height_cm: float) -> dict:
    try:
        validated = BMIInput(weight_kg=weight_kg, height_cm=height_cm)
    except Exception as e:
        return {
            "error": f"Invalid inputs: {_extract_validation_message(e)}",
            "weight_kg": weight_kg,
            "height_cm": height_cm,
        }

    height_m = validated.height_cm / 100.0
    bmi = round(validated.weight_kg / (height_m ** 2), 2)

    if bmi < 18.5:
        category = "Underweight"
        advice = "Your BMI suggests you may be underweight. Consider consulting a General Medicine doctor about healthy weight gain."
    elif bmi < 25.0:
        category = "Normal weight"
        advice = "Your BMI is within the healthy range. Maintain a balanced diet and regular physical activity."
    elif bmi < 30.0:
        category = "Overweight"
        advice = "Your BMI suggests you may be overweight. Consider consulting a General Medicine doctor about weight management."
    else:
        category = "Obese"
        advice = "Your BMI suggests obesity. It is recommended to consult a doctor for personalised guidance."

    return {
        "bmi": bmi,
        "category": category,
        "advice": advice,
        "weight_kg": validated.weight_kg,
        "height_cm": validated.height_cm,
        "disclaimer": (
            "This BMI result is for general informational purposes only "
            "and does not constitute medical advice or diagnosis."
        ),
    }


def _extract_validation_message(exc: Exception) -> str:
    try:
        errors = exc.errors()
        messages = [e.get("msg", "Invalid value") for e in errors]
        return "; ".join(messages)
    except Exception:
        return "weight and height must be positive numbers."