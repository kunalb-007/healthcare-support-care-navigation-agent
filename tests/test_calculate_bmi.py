import pytest
from app.tools.calculate_bmi import calculate_bmi


class TestCalculateBmiValidInput:
    def test_normal_weight_category(self):
        result = calculate_bmi(weight_kg=72, height_cm=175)
        assert "error" not in result
        assert result["bmi"] == 23.51
        assert result["category"] == "Normal weight"
        assert result["weight_kg"] == 72
        assert result["height_cm"] == 175

    def test_underweight_category(self):
        result = calculate_bmi(weight_kg=45, height_cm=175)
        assert result["category"] == "Underweight"
        assert result["bmi"] < 18.5

    def test_overweight_category(self):
        result = calculate_bmi(weight_kg=85, height_cm=170)
        assert result["category"] == "Overweight"
        assert 25.0 <= result["bmi"] < 30.0

    def test_obese_category(self):
        result = calculate_bmi(weight_kg=100, height_cm=165)
        assert result["category"] == "Obese"
        assert result["bmi"] >= 30.0

    def test_bmi_boundary_normal_lower(self):
        result = calculate_bmi(weight_kg=53.465, height_cm=170)
        assert result["category"] == "Normal weight"
        assert result["bmi"] == 18.5

    def test_bmi_boundary_overweight(self):
        result = calculate_bmi(weight_kg=72.25, height_cm=170)
        assert result["category"] == "Overweight"
        assert result["bmi"] == 25.0

    def test_result_contains_disclaimer(self):
        result = calculate_bmi(weight_kg=72, height_cm=175)
        assert "disclaimer" in result
        assert len(result["disclaimer"]) > 0

    def test_result_contains_advice(self):
        result = calculate_bmi(weight_kg=72, height_cm=175)
        assert "advice" in result
        assert len(result["advice"]) > 0


class TestCalculateBmiInvalidInput:
    def test_zero_weight_returns_error(self):
        result = calculate_bmi(weight_kg=0, height_cm=175)
        assert "error" in result
        assert "bmi" not in result

    def test_negative_weight_returns_error(self):
        result = calculate_bmi(weight_kg=-10, height_cm=175)
        assert "error" in result

    def test_zero_height_returns_error(self):
        result = calculate_bmi(weight_kg=70, height_cm=0)
        assert "error" in result
        assert "bmi" not in result

    def test_negative_height_returns_error(self):
        result = calculate_bmi(weight_kg=70, height_cm=-160)
        assert "error" in result

    def test_error_message_is_user_friendly(self):
        result = calculate_bmi(weight_kg=0, height_cm=175)
        assert isinstance(result["error"], str)
        assert len(result["error"]) > 0

    def test_inputs_echoed_on_error(self):
        result = calculate_bmi(weight_kg=0, height_cm=175)
        assert result["weight_kg"] == 0
        assert result["height_cm"] == 175