"""
app/auth.py
-----------
JWT authentication for the Healthcare Access & Appointment Assistant.

Provides patient authentication with bcrypt password hashing and
JWT token generation/verification.

This uses synthetic patient data only — no real patient information.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from app.config import settings
from app.logger import get_logger

log = get_logger(__name__)

# ------------------------------------------------------------------
# Password hashing
# ------------------------------------------------------------------
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)

# ------------------------------------------------------------------
# OAuth2 scheme — expects "Authorization: Bearer <token>"
# ------------------------------------------------------------------
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


# ------------------------------------------------------------------
# Synthetic patient database
# patient_id → {"username": str, "hashed_password": str}
#
# Maps to patient_id column in appointments table (P001-P006)
# ------------------------------------------------------------------
_PATIENT_DB: dict[str, dict] = {
    "P001": {"username": "rahul",  "hashed_password": pwd_context.hash("patient123")},
    "P002": {"username": "priya",  "hashed_password": pwd_context.hash("patient456")},
    "P003": {"username": "arun",   "hashed_password": pwd_context.hash("patient789")},
    "P004": {"username": "sunita", "hashed_password": pwd_context.hash("patientabc")},
    "P005": {"username": "vikram", "hashed_password": pwd_context.hash("patientdef")},
    "P006": {"username": "anjali", "hashed_password": pwd_context.hash("patientghi")},
}

# Reverse lookup: username → patient_id
_USERNAME_TO_PATIENT_ID: dict[str, str] = {
    v["username"]: k for k, v in _PATIENT_DB.items()
}


# ------------------------------------------------------------------
# Pydantic response model
# ------------------------------------------------------------------
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds


# ------------------------------------------------------------------
# Core auth functions
# ------------------------------------------------------------------

def authenticate_patient(username: str, password: str) -> Optional[str]:
    """
    Verify username + password against the synthetic patient DB.
    Returns patient_id on success, None on failure.
    """
    patient_id = _USERNAME_TO_PATIENT_ID.get(username.lower())
    if not patient_id:
        return None
    patient = _PATIENT_DB[patient_id]
    if not pwd_context.verify(password, patient["hashed_password"]):
        return None
    return patient_id


def create_access_token(patient_id: str) -> str:
    """
    Create a signed JWT containing the patient_id as the 'sub' claim.
    Expiry is set from settings.jwt_expiry_minutes.
    """
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expiry_minutes)
    payload = {
        "sub": patient_id,
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def get_current_patient_id(token: str = Depends(oauth2_scheme)) -> str:
    """
    FastAPI dependency: validates JWT and returns the patient_id (sub claim).

    Raises HTTP 401 if the token is missing, expired, or invalid.
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials. Please log in again.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        patient_id: str = payload.get("sub")
        if patient_id is None:
            raise credentials_exception
        # Verify patient still exists
        if patient_id not in _PATIENT_DB:
            raise credentials_exception
        return patient_id
    except JWTError:
        log.warning("JWT validation failed.")
        raise credentials_exception