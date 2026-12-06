"""
app/tools/get_appointment.py
-----------------------------
SQLite-backed appointment lookup tool.

Authentication and authorization:
  - The tool accepts an optional patient_id (from the JWT via run_agent).
  - When patient_id is provided, it verifies the appointment belongs to
    that patient before returning data. This prevents one patient from
    reading another's appointment details.
  - When patient_id is None (e.g. in tests that do not use auth), the
    ownership check is skipped — the caller is responsible for ensuring
    this is acceptable (e.g. admin context or unit test).

DB_PATH:
  Uses an absolute path relative to this file, not the working directory,
  so the database resolves correctly regardless of how the app is started.
"""

import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from app.logger import get_logger

log = get_logger(__name__)

# Absolute path: <project_root>/appointments.db
DB_PATH = str(Path(__file__).resolve().parent.parent.parent / "appointments.db")

_APPOINTMENT_ID_PATTERN = re.compile(r"^AP\d+$", re.IGNORECASE)


# ------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------

class AppointmentInput(BaseModel):
    appointment_id: str = Field(..., min_length=2, max_length=20)

    @field_validator("appointment_id", mode="before")
    @classmethod
    def normalise_and_validate(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Appointment ID must be a string.")
        v = v.strip().upper()
        if not _APPOINTMENT_ID_PATTERN.match(v):
            raise ValueError(
                f"'{v}' is not a valid appointment ID. "
                "Expected format: AP followed by digits, e.g. AP101."
            )
        return v


# ------------------------------------------------------------------
# Database initialisation
# ------------------------------------------------------------------

def init_appointments_db(db_path: str | None = None) -> None:
    """
    Create the appointments table and seed it with synthetic data.
    Safe to call multiple times — INSERT OR IGNORE prevents duplicates.

    Schema includes patient_id to support appointment ownership checks.
    patient_id maps to the JWT sub claim (e.g. 'P001').

    Called once at FastAPI startup via the lifespan context manager.
    """
    db_path = db_path or DB_PATH
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
                   CREATE TABLE IF NOT EXISTS appointments (
                                                               appointment_id TEXT PRIMARY KEY,
                                                               patient_id     TEXT NOT NULL,
                                                               patient_name   TEXT NOT NULL,
                                                               doctor_name    TEXT NOT NULL,
                                                               specialization TEXT NOT NULL,
                                                               date           TEXT NOT NULL,
                                                               time           TEXT NOT NULL,
                                                               status         TEXT NOT NULL,
                                                               notes          TEXT
                   )
                   """)

    # Synthetic patient data — patient_id links to auth.py _PATIENT_DB
    sample_appointments = [
        ("AP101", "P001", "Rahul Mehta",  "Dr. Sharma", "Cardiology",  "2026-09-20", "10:00 AM", "confirmed", "Follow-up for blood pressure check"),
        ("AP102", "P002", "Priya Singh",  "Dr. Patel",  "Cardiology",  "2026-09-22", "11:30 AM", "pending",   "Initial consultation"),
        ("AP103", "P003", "Arun Kumar",   "Dr. Mehta",  "Neurology",   "2026-09-18", "09:00 AM", "cancelled", "Cancelled by patient"),
        ("AP104", "P004", "Sunita Verma", "Dr. Rao",    "Orthopedics", "2026-09-25", "02:00 PM", "confirmed", "Knee pain evaluation"),
        ("AP105", "P005", "Vikram Nair",  "Dr. Sharma", "Cardiology",  "2026-09-28", "03:30 PM", "confirmed", "Routine cardiac checkup"),
        ("AP106", "P006", "Anjali Desai", "Dr. Mehta",  "Neurology",   "2026-09-30", "10:00 AM", "pending",   "Migraine assessment"),
    ]

    cursor.executemany(
        "INSERT OR IGNORE INTO appointments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        sample_appointments,
    )

    conn.commit()
    conn.close()
    log.info("Appointments database initialised.", extra={"db_path": db_path})


# ------------------------------------------------------------------
# Tool function
# ------------------------------------------------------------------

def get_appointment(
        appointment_id: str,
        patient_id: str | None = None,
        db_path: str | None = None,
) -> dict:
    """
    Look up an appointment by its unique ID.

    Args:
        appointment_id: Appointment ID string, e.g. 'AP101'. Case-insensitive.
        patient_id:     JWT patient_id for ownership verification.
                        When provided, the appointment is returned only if it
                        belongs to this patient. Raises no exception on mismatch
                        — returns an authorization-denied dict instead so the
                        agent can surface a friendly message.
        db_path:        Path to the SQLite database (injectable for tests).

    Returns:
        dict with full appointment details on success.
        dict with 'found: False' when the record does not exist.
        dict with 'authorized: False' when patient_id does not match.
        dict with 'error' key when a database error occurs.
    """
    db_path = db_path or DB_PATH

    # Validate the appointment ID format
    try:
        validated = AppointmentInput(appointment_id=appointment_id)
    except Exception as e:
        return {
            "error": _extract_validation_message(e),
            "appointment_id": appointment_id,
        }

    normalised_id = validated.appointment_id

    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM appointments WHERE appointment_id = ?",
            (normalised_id,),
        )
        row = cursor.fetchone()
        conn.close()

        if row is None:
            log.info("Appointment not found.", extra={"appointment_id": normalised_id})
            return {
                "found": False,
                "appointment_id": normalised_id,
                "message": (
                    f"No appointment found with ID '{normalised_id}'. "
                    "Please check the ID and try again."
                ),
            }

        # Ownership check: verify the caller owns this appointment
        if patient_id is not None and row["patient_id"] != patient_id:
            log.warning(
                "Appointment ownership check failed.",
                extra={
                    "appointment_id": normalised_id,
                    "requesting_patient": patient_id,
                },
            )
            return {
                "found": True,
                "authorized": False,
                "appointment_id": normalised_id,
                "message": (
                    "You are not authorized to view this appointment. "
                    "Please provide your own appointment ID."
                ),
            }

        log.info(
            "Appointment retrieved.",
            extra={"appointment_id": normalised_id, "status": row["status"]},
        )
        return {
            "found": True,
            "authorized": True,
            "appointment_id":  row["appointment_id"],
            "patient_name":    row["patient_name"],
            "doctor_name":     row["doctor_name"],
            "specialization":  row["specialization"],
            "date":            row["date"],
            "time":            row["time"],
            "status":          row["status"],
            "notes":           row["notes"],
        }

    except sqlite3.Error as e:
        log.error(
            "SQLite error during appointment lookup.",
            extra={"appointment_id": normalised_id, "error": str(e)},
        )
        return {
            "error": "Appointment lookup is temporarily unavailable. Please try again.",
            "appointment_id": normalised_id,
        }


def _extract_validation_message(exc: Exception) -> str:
    try:
        errors = exc.errors()
        return "; ".join(e.get("msg", "Invalid value") for e in errors)
    except Exception:
        return "Invalid appointment ID format."