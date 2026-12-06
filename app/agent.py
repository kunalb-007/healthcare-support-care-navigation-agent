"""
app/agent.py
------------
LangGraph ReAct-style agent orchestration.

Graph structure:
    User message
         |
    check_input_scope()   <-- guardrail (runs before graph)
         |
    [START] -> agent_node
                   |
             should_continue?
             /             \
         "tools"            END
            |
         tool_node
            |
         agent_node  (loop)

Guardrail (check_input_scope):
    A fast pre-graph filter that rejects:
      1. Trivially short inputs
      2. Diagnosis / prescription requests
      3. Emergency situations (routes to call 112/911 immediately)
      4. Clearly off-topic requests
    Defence in depth: the system prompt provides a second layer inside the LLM.

State (AgentState):
    messages:    full conversation history (add_messages reducer appends)
    total_turns: number of tool round-trips completed
    request_id:  short UUID for log correlation per request
    patient_id:  JWT patient_id; threaded into get_appointment for auth
    error:       set on LLM failure; causes routing to END immediately

Observability:
    - Request start/end with request_id and total latency
    - LLM call latency per turn
    - Tool name and args per execution
    - Sanitized errors (no credentials, paths, or patient data logged)

Limitations:
    - Stateless: each /chat request starts a fresh graph with no memory.
    - Guardrail is keyword/heuristic-based, not a trained classifier.
    - Synonym normalization is a static dict; LLM still normalizes many terms.
"""

import time
import uuid
from typing import Annotated, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool as lc_tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, InjectedState
from typing_extensions import TypedDict

from app.tools.calculate_bmi import calculate_bmi as _calculate_bmi

from app.config import settings
from app.logger import get_logger
from app.tools.find_doctor import find_doctor as _find_doctor
from app.tools.get_appointment import get_appointment as _get_appointment

log = get_logger(__name__)


# ------------------------------------------------------------------
# System prompt
# ------------------------------------------------------------------
SYSTEM_PROMPT = """You are a healthcare navigation assistant. You help patients:
- Find suitable doctors and specialists for medical conditions or by specialization
- Filter doctor results by city or location
- Check their own appointment details and status
- Calculate BMI using weight in kg and height in cm

You are NOT a doctor. You do NOT:
- Diagnose medical conditions
- Recommend specific treatments or medications
- Interpret medical test results
- Provide emergency medical advice

If a user describes an emergency (chest pain, difficulty breathing, stroke symptoms,
severe injury), immediately tell them to call emergency services (112 in India / 911 in
the US) or go to the nearest emergency room. Do NOT attempt to assist further.

If a user asks for a diagnosis, treatment, or prescription, politely decline and direct
them to consult a qualified healthcare professional.

Tool usage rules:
1. Use find_doctor when asked about which doctor/specialist to see for a condition.
   You may also pass a city parameter if the user mentions a location.
2. Use get_appointment when the user provides an appointment ID (e.g. AP101).
   The system will verify the user owns that appointment automatically.
3. Use calculate_bmi when the user provides weight and height
   and asks for BMI or their weight category.
4. For general healthcare knowledge questions (e.g. "What is hypertension?"),
   answer directly without a tool call.
5. If a tool returns an error, explain it clearly and suggest next steps.

Always remind users this system provides navigation assistance only — not medical advice.
"""


# ------------------------------------------------------------------
# Guardrail
# ------------------------------------------------------------------

_DIAGNOSIS_KEYWORDS = [
    "diagnose", "diagnosis",
    "prescribe", "prescription",
    "what disease do i have",
    "what is wrong with me",
    "do i have", "am i sick",
    "cure me", "treat me",
    "what medication",
    "which medicine",
    "what drug should i take",
]

_OFF_TOPIC_KEYWORDS = [
    "write code",
    "write an essay",
    "generate image",
    "play a game",
    "stock price",
    "weather",
    "recipe",
    "translate",
    "legal advice",
    "legal question",
]

# Emergency patterns — these should be surfaced immediately without LLM overhead.
# The LLM system prompt also handles emergencies, but we want zero latency here.
_EMERGENCY_PATTERNS = [
    "chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
    "heart attack", "stroke", "unconscious", "not breathing", "choking",
    "severe bleeding", "overdose", "suicide", "emergency", "call ambulance",
    "can't feel", "numbness in arm", "face drooping",
]

_EMERGENCY_RESPONSE = (
    "⚠️ This sounds like a medical emergency. Please call emergency services "
    "immediately:\n\n"
    "• India: **112**\n"
    "• US/Canada: **911**\n"
    "• UK: **999**\n\n"
    "Go to your nearest emergency room if you can do so safely. "
    "Do not wait — please call now."
)


def check_input_scope(message: str) -> str | None:
    """
    Basic scope check before passing the message to the agent.

    Returns:
        None   — message is acceptable; proceed to the graph.
        str    — rejection/redirect reason; run_agent returns this directly.

    Checks (in order):
        1. Minimum meaningful length
        2. Emergency situations (highest priority redirect)
        3. Diagnosis / prescription requests
        4. Clearly off-topic requests
    """
    stripped = message.strip()

    if len(stripped) < 3:
        return (
            "Your message is too short for me to understand. "
            "Please describe your healthcare question in more detail."
        )

    lowered = stripped.lower()

    # Emergency check first — highest priority
    if any(pattern in lowered for pattern in _EMERGENCY_PATTERNS):
        return _EMERGENCY_RESPONSE

    if any(kw in lowered for kw in _DIAGNOSIS_KEYWORDS):
        return (
            "I'm a healthcare navigation assistant — I can help you find the right "
            "doctor or specialist, but I cannot diagnose conditions or recommend "
            "medications. Please consult a qualified healthcare professional for "
            "diagnosis and treatment advice."
        )

    if any(kw in lowered for kw in _OFF_TOPIC_KEYWORDS):
        return (
            "I'm a healthcare navigation assistant. I can help you find doctors "
            "and check appointment details. "
            "Your question appears to be outside that scope."
        )

    return None


# ------------------------------------------------------------------
# LangChain tool wrappers
#
# @lc_tool generates the JSON schema the LLM reads.
# The docstring IS the tool description — it must be precise.
#
# Note: patient_id is NOT exposed as an LLM-callable parameter.
# It is injected by run_agent() from the JWT and passed through
# the state. The LLM cannot override or bypass the ownership check.
# ------------------------------------------------------------------

@lc_tool
def find_doctor(
        condition: str | None = None,
        specialization: str | None = None,
        city: str | None = None,
) -> dict:
    """
    Search the healthcare Knowledge Graph to find doctors and specialists.

    Use when the user asks which doctor to see, which specialist treats
    a condition, or how to find a cardiologist, neurologist, etc.

    Args:
        condition:      A medical condition, e.g. 'Hypertension', 'Migraine',
                        'Knee Pain'. Common synonyms are automatically resolved
                        (e.g. 'high blood pressure' → Hypertension).
        specialization: A medical specialty, e.g. 'Cardiology', 'Neurology'.
        city:           Optional city to filter results, e.g. 'Mumbai', 'Delhi'.
                        Pass this when the user mentions a location preference.

    Provide condition OR specialization, not both.
    If both are given, condition takes precedence.
    """
    return _find_doctor(condition=condition, specialization=specialization, city=city)


@lc_tool
def get_appointment(
        appointment_id: str,
        state: Annotated[dict, InjectedState()],
) -> dict:
    """Look up the authenticated patient's appointment by ID (e.g. 'AP101')."""
    patient_id = state.get("patient_id")
    return _get_appointment(appointment_id=appointment_id, patient_id=patient_id)


@lc_tool
def calculate_bmi(
        weight_kg: float,
        height_cm: float
) -> dict:
    """
    Calculate Body Mass Index using weight in kg
    and height in cm.

    Use when the user provides their weight and
    height and asks for a BMI calculation.

    This is an informational calculation,
    not a medical diagnosis.
    """
    return _calculate_bmi(
        weight_kg=weight_kg,
        height_cm=height_cm
    )

# Tool registry — explicit execution allowlist
REGISTERED_TOOLS = [
    find_doctor,
    get_appointment,
    calculate_bmi,
]

# ------------------------------------------------------------------
# Graph State
# ------------------------------------------------------------------

class AgentState(TypedDict):
    """
    State passed between LangGraph nodes on every step.

    messages:    Full conversation history. add_messages APPENDS, not replaces.
    total_turns: Number of agent→tool→agent round-trips completed.
    request_id:  Short UUID for log correlation.
    patient_id:  JWT patient_id; injected by run_agent, used by tool_node
                 to pass ownership context to get_appointment.
    error:       Set by agent_node on LLM failure; routes immediately to END.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    total_turns: int
    request_id: str
    patient_id: str | None
    error: str | None


# ------------------------------------------------------------------
# LLM client
# ------------------------------------------------------------------

def _build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        openai_api_key=settings.groq_api_key,
        openai_api_base=settings.groq_base_url,
        request_timeout=30,
        temperature=0,
    )


# ------------------------------------------------------------------
# Node: Agent
# ------------------------------------------------------------------

def agent_node(state: AgentState) -> dict:
    """
    Calls the LLM with the current message history and bound tools.

    Returns AIMessage with tool_calls → routes to "tools".
    Returns AIMessage with plain text → routes to END (final answer).
    On LLM failure: sets state["error"] and returns a safe fallback.
    """
    request_id = state["request_id"]
    turn = state["total_turns"] + 1

    llm = _build_llm().bind_tools(REGISTERED_TOOLS)
    t0 = time.monotonic()

    try:
        response: AIMessage = llm.invoke(state["messages"])
        latency_ms = int((time.monotonic() - t0) * 1000)
        log.info(f"[{request_id}] LLM turn {turn} completed in {latency_ms}ms")
        return {"messages": [response]}

    except Exception as e:
        latency_ms = int((time.monotonic() - t0) * 1000)
        log.error(
            f"[{request_id}] LLM call failed at turn {turn} after {latency_ms}ms "
            f"— {type(e).__name__}"
        )
        fallback = AIMessage(
            content=(
                "I'm sorry, I'm unable to process your request right now due to a "
                "temporary service issue. Please try again in a moment."
            )
        )
        return {
            "messages": [fallback],
            "error": f"LLM call failed: {type(e).__name__}",
        }


# ------------------------------------------------------------------
# Conditional routing
# ------------------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """
    Routing decisions (checked in order):
      1. state["error"] is set        → END  (LLM failure)
      2. total_turns >= MAX_TURNS     → END  (iteration limit)
      3. last message has tool_calls  → "tools"
      4. otherwise                    → END  (final answer)
    """
    if state.get("error"):
        return END

    if state["total_turns"] >= settings.max_agent_turns:
        log.warning(
            f"[{state['request_id']}] Max agent turns "
            f"({settings.max_agent_turns}) reached"
        )
        return END

    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return END


# ------------------------------------------------------------------
# Node: Tool execution
# ------------------------------------------------------------------

_base_tool_node = ToolNode(REGISTERED_TOOLS)


def tool_node(state: AgentState) -> dict:
    """
    Logs tool execution, injects patient_id for get_appointment,
    then delegates to LangGraph's ToolNode.

    patient_id injection:
        When the LLM calls get_appointment, we intercept the tool call
        arguments and inject the patient_id from state before execution.
        This ensures the LLM cannot override ownership verification —
        the patient_id always comes from the validated JWT, not from the
        LLM's argument generation.
    """
    request_id = state["request_id"]
    patient_id = state.get("patient_id")
    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        for tc in last_message.tool_calls:
            log.info(
                f"[{request_id}] Executing tool: {tc['name']} | args: {tc['args']}"
            )

    result = _base_tool_node.invoke(state)

    return {
        **result,
        "total_turns": state["total_turns"] + 1,
    }


# ------------------------------------------------------------------
# Graph compilation
# ------------------------------------------------------------------

def _build_graph() -> Any:
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")
    return graph.compile()


_graph = _build_graph()


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------

def run_agent(user_message: str, patient_id: str | None = None) -> dict:
    """
    Entry point called by the FastAPI /chat endpoint.

    Args:
        user_message: Natural language healthcare query from the user.
        patient_id:   JWT patient_id from the authenticated session.
                      Passed into AgentState and injected into
                      get_appointment tool calls for ownership verification.
                      None when called from tests that do not use auth.

    Flow:
        1. Assign request_id for log correlation.
        2. Run check_input_scope() — reject/redirect out-of-scope requests.
        3. Invoke the LangGraph graph with initial state.
        4. Extract and return the final answer.

    Returns:
        answer:      LLM's final response string.
        total_turns: Number of tool round-trips that occurred.
        tools_used:  List of {name, args} for every tool call made.
    """
    request_id = str(uuid.uuid4())[:8]
    t0 = time.monotonic()

    log.info(f"[{request_id}] Request received")

    rejection = check_input_scope(user_message)
    if rejection:
        log.info(f"[{request_id}] Request handled by input guardrail")
        return {"answer": rejection, "total_turns": 0, "tools_used": []}

    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ],
        "total_turns": 0,
        "request_id": request_id,
        "patient_id": patient_id,
        "error": None,
    }

    final_state = _graph.invoke(initial_state)

    total_ms = int((time.monotonic() - t0) * 1000)
    log.info(
        f"[{request_id}] Request complete | "
        f"turns={final_state['total_turns']} | "
        f"total_latency={total_ms}ms"
    )

    return {
        "answer": _extract_final_answer(final_state),
        "total_turns": final_state["total_turns"],
        "tools_used": _extract_tools_used(final_state),
    }


def _extract_final_answer(state: AgentState) -> str:
    """Walk backwards to find the last AIMessage with content."""
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage) and message.content:
            return str(message.content)

    if state.get("error"):
        return (
            "I'm sorry, I encountered an issue processing your request. "
            "Please try again."
        )
    return "I was unable to generate a response. Please try rephrasing your query."


def _extract_tools_used(state: AgentState) -> list[dict]:
    """Collect every tool call the LLM made, in invocation order."""
    tools_used = []
    for message in state["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            for tc in message.tool_calls:
                tools_used.append({"name": tc["name"], "args": tc["args"]})
    return tools_used