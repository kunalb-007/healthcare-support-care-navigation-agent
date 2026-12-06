"""
app/graph/neo4j_client.py
--------------------------
Neo4j driver wrapper providing parameterized Cypher queries
for doctor discovery and related graph lookups.

Uses lazy driver initialization, explicit session management,
and safe error propagation to the calling tool.

Queries:
  1. find_doctors_by_specialization — single-hop: Doctor→Specialization
  2. find_doctors_by_condition      — multi-hop:  Condition→Specialization←Doctor
  3. find_related_conditions        — one-hop:    Condition→Condition

Both doctor search methods accept an optional city parameter that adds
a WHERE filter on Hospital.location (case-insensitive).
"""

from app.config import settings
from app.logger import get_logger

log = get_logger(__name__)


class Neo4jClient:
    """
    Thin wrapper around the Neo4j Python driver.
    Intended as a module-level singleton via get_neo4j_client().
    """

    def __init__(self) -> None:
        from neo4j import GraphDatabase

        log.info(
            "Connecting to Neo4j.",
            extra={"uri": settings.neo4j_uri, "user": settings.neo4j_user},
        )
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    def close(self) -> None:
        self._driver.close()
        log.info("Neo4j driver closed.")

    def verify_connectivity(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception as e:
            log.exception("Neo4j connectivity check failed: %s", e)
            return False

    # ------------------------------------------------------------------
    # Query 1 — find doctors directly by specialization (single hop)
    # Doctor -[:SPECIALIZES_IN]-> Specialization
    # Doctor -[:WORKS_AT]-> Hospital
    # Optional city filter on Hospital.location
    # ------------------------------------------------------------------
    def find_doctors_by_specialization(
            self, specialization: str, city: str | None = None
    ) -> list[dict]:
        city_clause = "AND toLower(h.location) = toLower($city)" if city else ""
        query = f"""
        MATCH (d:Doctor)-[:SPECIALIZES_IN]->(s:Specialization),
              (d)-[:WORKS_AT]->(h:Hospital)
        WHERE toLower(s.name) = toLower($specialization)
              {city_clause}
        RETURN d.name             AS doctor,
               s.name             AS specialization,
               h.name             AS hospital,
               h.location         AS location,
               d.experience_years AS experience_years
        ORDER BY d.experience_years DESC
        """
        params = {"specialization": specialization}
        if city:
            params["city"] = city
        with self._driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    # ------------------------------------------------------------------
    # Query 2 — find doctors by medical condition (multi-hop traversal)
    # Condition -[:TREATED_BY]-> Specialization <-[:SPECIALIZES_IN]- Doctor
    # Doctor -[:WORKS_AT]-> Hospital
    # Optional city filter on Hospital.location
    # ------------------------------------------------------------------
    def find_doctors_by_condition(
            self, condition: str, city: str | None = None
    ) -> list[dict]:
        city_clause = "AND toLower(h.location) = toLower($city)" if city else ""
        query = f"""
        MATCH (c:Condition)-[:TREATED_BY]->(s:Specialization)
              <-[:SPECIALIZES_IN]-(d:Doctor),
              (d)-[:WORKS_AT]->(h:Hospital)
        WHERE toLower(c.name) = toLower($condition)
              {city_clause}
        RETURN d.name             AS doctor,
               s.name             AS specialization,
               h.name             AS hospital,
               h.location         AS location,
               d.experience_years AS experience_years
        ORDER BY d.experience_years DESC
        """
        params = {"condition": condition}
        if city:
            params["city"] = city
        with self._driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    # ------------------------------------------------------------------
    # Query 3 — get conditions related to a given condition (one hop)
    # Condition -[:RELATED_TO]-> Condition
    # ------------------------------------------------------------------
    def find_related_conditions(self, condition: str) -> list[dict]:
        query = """
        MATCH (c:Condition)-[:RELATED_TO]->(related:Condition)
        WHERE toLower(c.name) = toLower($condition)
        RETURN related.name AS related_condition
        """
        with self._driver.session() as session:
            result = session.run(query, condition=condition)
            return [dict(record) for record in result]


# ------------------------------------------------------------------
# Module-level singleton
# ------------------------------------------------------------------
_neo4j_client: Neo4jClient | None = None


def get_neo4j_client() -> Neo4jClient:
    """Return the shared Neo4jClient instance, creating it on first call."""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client


def close_neo4j_client() -> None:
    """Close and release the shared client. Called during app shutdown."""
    global _neo4j_client
    if _neo4j_client is not None:
        _neo4j_client.close()
        _neo4j_client = None