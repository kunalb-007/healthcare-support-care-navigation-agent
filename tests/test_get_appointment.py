import pytest
import app.tools.get_appointment as appt_module
from app.tools.get_appointment import get_appointment, init_appointments_db


@pytest.fixture(autouse=True)
def use_temp_db(tmp_path, monkeypatch):
    db_file = str(tmp_path / "test_appointments.db")
    monkeypatch.setattr(appt_module, "DB_PATH", db_file)
    init_appointments_db()
    yield db_file


class TestGetAppointmentSuccess:
    def test_found_appointment_has_expected_keys(self):
        result = get_appointment("AP101")
        expected_keys = {
            "found", "authorized", "appointment_id", "patient_name",
            "doctor_name", "specialization", "date", "time", "status", "notes",
        }
        assert set(result.keys()) == expected_keys

    def test_patient_can_access_own_appointment(self):
        result = get_appointment("AP101", patient_id="P001")
        assert result["authorized"] is True

    def test_patient_cannot_access_another_patients_appointment(self):
        result = get_appointment("AP101", patient_id="P002")  # AP101 belongs to P001
        assert result["found"] is True
        assert result["authorized"] is False

    def test_found_is_true(self):
        assert get_appointment("AP101")["found"] is True

    def test_correct_appointment_data(self):
        result = get_appointment("AP101")
        assert result["appointment_id"] == "AP101"
        assert result["patient_name"] == "Rahul Mehta"
        assert result["doctor_name"] == "Dr. Sharma"
        assert result["specialization"] == "Cardiology"
        assert result["status"] == "confirmed"

    def test_case_insensitive_lookup(self):
        result = get_appointment("ap101")
        assert result["found"] is True
        assert result["appointment_id"] == "AP101"

    def test_mixed_case_lookup(self):
        assert get_appointment("Ap101")["found"] is True

    def test_cancelled_appointment_returned(self):
        result = get_appointment("AP103")
        assert result["found"] is True
        assert result["status"] == "cancelled"

    def test_pending_appointment_returned(self):
        result = get_appointment("AP102")
        assert result["found"] is True
        assert result["status"] == "pending"

    def test_whitespace_stripped(self):
        assert get_appointment("  AP101  ")["found"] is True


class TestGetAppointmentNotFound:
    def test_unknown_id_returns_found_false(self):
        assert get_appointment("AP999")["found"] is False

    def test_unknown_id_contains_message(self):
        result = get_appointment("AP999")
        assert "message" in result
        assert "AP999" in result["message"]

    def test_unknown_id_no_exception_raised(self):
        result = get_appointment("AP000")
        assert "error" not in result or result.get("found") is False


class TestGetAppointmentValidation:
    def test_invalid_format_returns_error(self):
        assert "error" in get_appointment("INVALID")

    def test_empty_string_returns_error(self):
        assert "error" in get_appointment("")

    def test_numeric_only_returns_error(self):
        assert "error" in get_appointment("101")

    def test_error_does_not_expose_internals(self):
        result = get_appointment("INVALID_FORMAT")
        if "error" in result:
            error_msg = result["error"].lower()
            assert "sqlite" not in error_msg
            assert "/tmp" not in error_msg
            assert "traceback" not in error_msg