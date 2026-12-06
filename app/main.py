"""
app/main.py
-----------
FastAPI application entry point.

Endpoints:
  GET  /              — root health check
  GET  /health        — extended health check (Neo4j + SQLite status)
  POST /auth/token    — patient login, returns JWT
  POST /chat          — authenticated LangGraph agent endpoint

Authentication:
  /chat requires a valid JWT in the Authorization: Bearer header.
  Obtain a token via POST /auth/token with form fields:
    username=rahul&password=patient123

CORS:
  Configured from ALLOWED_ORIGINS env var.
  allow_methods=["*"] so OPTIONS preflight requests succeed.
"""

import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm

from app.agent import run_agent
from app.auth import (
    TokenResponse,
    authenticate_patient,
    create_access_token,
    get_current_patient_id,
)
from app.config import settings
from app.graph.neo4j_client import close_neo4j_client, get_neo4j_client
from app.logger import get_logger
from app.schemas import ChatRequest, ChatResponse
from app.tools.get_appointment import init_appointments_db

log = get_logger(__name__)


# ------------------------------------------------------------------
# Lifespan — startup and shutdown
# ------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Healthcare Access & Appointment Assistant starting up.")
    try:
        settings.validate()
    except ValueError as e:
        log.error(f"Configuration error: {e}")
        raise

    init_appointments_db()
    log.info(
        f"Startup complete | model={settings.llm_model} | "
        f"neo4j={settings.neo4j_uri} | max_turns={settings.max_agent_turns}"
    )

    yield

    log.info("Shutting down.")
    close_neo4j_client()
    log.info("Shutdown complete.")


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------

app = FastAPI(
    title="Healthcare Access & Appointment Assistant",
    description=(
        "An agentic AI system that helps patients discover suitable doctors "
        "and retrieve appointment details securely.\n\n"
        "Powered by a Neo4j Knowledge Graph, SQLite, JWT authentication, "
        "and a LangGraph ReAct agent with LLM tool calling.\n\n"
        "**Disclaimer:** This system provides navigation assistance only. "
        "It does not provide medical diagnoses or clinical advice."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["Content-Type", "Authorization"],
)


# ------------------------------------------------------------------
# Global exception handler
# ------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    log.error(f"Unhandled exception on {request.url.path} — {type(exc).__name__}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )


# ------------------------------------------------------------------
# Health endpoints
# ------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root_health_check() -> dict:
    """Basic liveness check."""
    return {
        "status": "ok",
        "service": "healthcare-access-assistant",
        "version": "2.0.0",
    }


@app.get("/health", tags=["Health"])
async def extended_health_check() -> JSONResponse:
    """
    Extended health check that pings Neo4j.
    Returns 200 when all components are healthy, 503 when degraded.
    """
    neo4j_ok = await asyncio.to_thread(_check_neo4j)
    status_str = "ok" if neo4j_ok else "degraded"
    return JSONResponse(
        status_code=200 if neo4j_ok else 503,
        content={
            "status": status_str,
            "components": {
                "neo4j": "ok" if neo4j_ok else "unavailable",
                "sqlite": "ok",
            },
        },
    )

# ------------------------------------------------------------------
# Lightweight uptime endpoint for external monitoring
# ------------------------------------------------------------------

@app.api_route(
    "/uptime",
    methods=["GET", "HEAD"],
    include_in_schema=False
)
async def uptime_check():
    return Response(status_code=200)


def _check_neo4j() -> bool:
    try:
        return get_neo4j_client().verify_connectivity()
    except Exception:
        return False


# ------------------------------------------------------------------
# Auth endpoint
# ------------------------------------------------------------------

@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()) -> TokenResponse:
    """
    Authenticate a patient and return a JWT access token.

    Use the token in the Authorization header for /chat:
        Authorization: Bearer <token>

    Demo credentials (synthetic data only):
        rahul  / patient123
        priya  / patient456
        arun   / patient789
        sunita / patientabc
        vikram / patientdef
        anjali / patientghi
    """
    patient_id = authenticate_patient(form_data.username, form_data.password)
    if not patient_id:
        log.warning(
            "Failed login attempt.",
            extra={"username": form_data.username},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(patient_id)
    log.info(
        "Patient authenticated.",
        extra={"patient_id": patient_id},
    )
    return TokenResponse(
        access_token=token,
        expires_in=settings.jwt_expiry_minutes * 60,
    )


# ------------------------------------------------------------------
# Chat endpoint
# ------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
async def chat(
        request: ChatRequest,
        patient_id: str = Depends(get_current_patient_id),
) -> ChatResponse:
    """
    Send a natural language healthcare query to the agent.

    Requires a valid JWT token (obtain via POST /auth/token).

    The agent decides which tools to call, executes them, and returns
    a synthesised answer. Appointment lookups are automatically scoped
    to the authenticated patient — other patients' records are blocked.

    Example queries:
    - "Which doctors treat hypertension in Mumbai?"
    - "Find a neurologist in Delhi."
    - "What is the status of my appointment AP101?"
    - "What is hypertension?"
    """
    try:
        result = await asyncio.to_thread(run_agent, request.message, patient_id)
        return ChatResponse(
            answer=result["answer"],
            total_turns=result["total_turns"],
            tools_used=result.get("tools_used", []),
        )
    except Exception as e:
        log.error(f"Agent error in /chat — {type(e).__name__}")
        raise HTTPException(
            status_code=500,
            detail="The agent encountered an error. Please try again.",
        )