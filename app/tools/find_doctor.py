"""
app/tools/find_doctor.py
------------------------
Neo4j-based doctor discovery tool.

Features:
  - Search by medical condition (multi-hop graph traversal)
  - Search by specialization (single-hop)
  - Optional city/location filter (Hospital.location property)
  - Condition synonym normalization (e.g. 'high blood pressure' → 'Hypertension')
  - Related conditions surfaced from RELATED_TO graph edges (genuine graph data)
  - Safe error handling — Neo4j failures return a user-friendly dict, never raise
"""

from pydantic import BaseModel, Field, model_validator

from app.graph.neo4j_client import get_neo4j_client
from app.logger import get_logger

log = get_logger(__name__)


# ------------------------------------------------------------------
# Condition synonym map
#
# Maps common layperson terms and abbreviations to the canonical
# condition names stored in the Neo4j graph.
#
# Why here and not in the LLM? The LLM can normalize many terms,
# but it's unreliable for abbreviations ('BP') and regional terms.
# A small deterministic map here guarantees correct graph lookups
# regardless of which model or temperature is used.
#
# Extend this dict as the graph grows.
# ------------------------------------------------------------------
CONDITION_SYNONYMS = {
    "high blood pressure": "Hypertension",
    "hbp": "Hypertension",
    "hypertension": "Hypertension",
    "coronary artery disease": "Heart Disease",
    "cad": "Heart Disease",
    "migraines": "Migraine",
    "brain stroke": "Stroke",
    "cerebrovascular accident": "Stroke",
    "cva": "Stroke",
    "type 1 diabetes": "Diabetes",
    "type 2 diabetes": "Diabetes",
    "hypothyroidism": "Thyroid Disorder",
    "hyperthyroidism": "Thyroid Disorder",
}


def normalize_condition(condition: str) -> str:
    """
    Map layperson synonyms to canonical graph condition names.
    Falls back to the original string (title-cased) if no match found.
    """
    return CONDITION_SYNONYMS.get(condition.lower().strip(), condition.strip())


# ------------------------------------------------------------------
# Input validation
# ------------------------------------------------------------------

class FindDoctorInput(BaseModel):
    """
    At least one of condition or specialization must be provided.
    Both may be provided; condition takes precedence.
    city is optional — when provided, results are filtered by Hospital.location.
    """
    condition: str | None = Field(
        default=None,
        description=(
            "A medical condition or diagnosis, e.g. 'Hypertension', 'Migraine'. "
            "Use this when the user describes a symptom or medical condition."
        ),
    )
    specialization: str | None = Field(
        default=None,
        description=(
            "A medical specialization, e.g. 'Cardiology', 'Neurology'. "
            "Use this when the user asks for a specific type of doctor."
        ),
    )
    city: str | None = Field(
        default=None,
        description=(
            "City or location to filter results, e.g. 'Mumbai', 'Delhi'. "
            "Optional — omit to search across all locations."
        ),
    )

    @model_validator(mode="after")
    def at_least_one_field(self) -> "FindDoctorInput":
        if not self.condition and not self.specialization:
            raise ValueError(
                "Provide either a medical condition or a specialization name."
            )
        return self


# ------------------------------------------------------------------
# Tool function
# ------------------------------------------------------------------

def find_doctor(
        condition: str | None = None,
        specialization: str | None = None,
        city: str | None = None,
) -> dict:
    """
    Search the Neo4j Knowledge Graph for doctors.

    Args:
        condition:      Medical condition, e.g. 'Hypertension'. Synonyms are
                        normalized before querying (e.g. 'high blood pressure'
                        maps to 'Hypertension').
        specialization: Medical specialization, e.g. 'Cardiology'.
        city:           Optional city filter, e.g. 'Mumbai'. Case-insensitive.

    Returns:
        dict with:
            doctors          — list of matching doctor records
            count            — number of doctors found
            query_type       — "condition" or "specialization"
            query_value      — the canonical value searched (after synonym normalization)
            city_filter      — city used for filtering (if any)
            related_conditions — (condition queries only) related conditions from graph
            message          — (when no results) human-readable explanation
        On error:
            error            — sanitized error message
    """
    try:
        validated = FindDoctorInput(condition=condition, specialization=specialization, city=city)
    except Exception as e:
        return {"error": _extract_validation_message(e)}

    # Normalize condition synonym before querying
    effective_condition = normalize_condition(validated.condition) if validated.condition else None
    effective_spec = validated.specialization if not effective_condition else None
    effective_city = validated.city.strip() if validated.city else None

    client = get_neo4j_client()

    try:
        if effective_condition:
            return _search_by_condition(client, effective_condition, effective_city)
        else:
            return _search_by_specialization(client, effective_spec, effective_city)

    except Exception as e:
        log.error(
            "Neo4j query failed in find_doctor.",
            extra={
                "condition": effective_condition,
                "specialization": effective_spec,
                "city": effective_city,
                "error": str(e),
            },
        )
        return {
            "error": (
                "Doctor search is temporarily unavailable due to a database issue. "
                "Please try again in a moment."
            )
        }


# ------------------------------------------------------------------
# Private helpers
# ------------------------------------------------------------------

def _search_by_condition(client, condition: str, city: str | None) -> dict:
    log.info("Searching doctors by condition.", extra={"condition": condition, "city": city})

    doctors = client.find_doctors_by_condition(condition, city=city)
    related = client.find_related_conditions(condition)
    related_names = [r["related_condition"] for r in related]

    base = {
        "query_type": "condition",
        "query_value": condition,
        "related_conditions": related_names,
    }
    if city:
        base["city_filter"] = city

    if not doctors:
        return {
            **base,
            "doctors": [],
            "count": 0,
            "message": (
                    f"No doctors found for condition '{condition}'"
                    + (f" in '{city}'" if city else "")
                    + " in the Knowledge Graph."
            ),
        }

    return {**base, "doctors": doctors, "count": len(doctors)}


def _search_by_specialization(client, specialization: str, city: str | None) -> dict:
    log.info("Searching doctors by specialization.", extra={"specialization": specialization, "city": city})

    doctors = client.find_doctors_by_specialization(specialization, city=city)

    base = {
        "query_type": "specialization",
        "query_value": specialization,
    }
    if city:
        base["city_filter"] = city

    if not doctors:
        return {
            **base,
            "doctors": [],
            "count": 0,
            "message": (
                    f"No doctors found for specialization '{specialization}'"
                    + (f" in '{city}'" if city else "")
                    + " in the Knowledge Graph."
            ),
        }

    return {**base, "doctors": doctors, "count": len(doctors)}


def _extract_validation_message(exc: Exception) -> str:
    try:
        errors = exc.errors()
        return "; ".join(e.get("msg", "Invalid value") for e in errors)
    except Exception:
        return "Invalid arguments: provide either a condition or a specialization."