"""
Math agent: NVIDIA Build free API (Llama 3.3 70B by default) + LangChain 1.x.

Run locally:   python math_agent.py
Used by:       api.py (the web service deployed on Render)

Needs this environment variable (in .env locally, in Render's Environment tab when deployed):
    NVIDIA_API_KEY   your key from build.nvidia.com (starts with nvapi-)
Optional:
    NVIDIA_MODEL     defaults to meta/llama-3.3-70b-instruct
"""

import logging
import os
import re

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()  # loads .env locally; on Render the variables come from the dashboard


# ---------- Tools ----------
@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


@tool
def subtract(a: float, b: float) -> float:
    """Subtract b from a and return the difference (a - b)."""
    return a - b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the product."""
    return a * b


@tool
def divide(a: float, b: float) -> float | str:
    """Divide a by b and return the quotient (a / b)."""
    if b == 0:
        return "Error: cannot divide by zero."
    return a / b


@tool
def power(base: float, exponent: float) -> float | str:
    """Raise base to the power of exponent (base ** exponent)."""
    try:
        result = base**exponent
    except (ZeroDivisionError, OverflowError) as e:
        return f"Error: {e}"
    if isinstance(result, complex):
        return "Error: result is not a real number."
    return result


TOOLS = [add, subtract, multiply, divide, power]


# ---------- Model ----------
def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable {name}. Add it to .env or to Render's Environment tab.")
    return value


# NVIDIA retires free models often, so try these in order and use the first one
# that NVIDIA currently serves. NVIDIA_MODEL (if set) is tried first.
PREFERRED_MODELS = [
    "deepseek-ai/deepseek-v3.2",
    "z-ai/glm-4.7",
    "mistralai/mistral-nemotron",
    "nvidia/nemotron-3.5-bolt-e4b",
    "nvidia/nemotron-3-nano-30b-a3b",
    "qwen/qwen3-next-80b-a3b-instruct",
]

log = logging.getLogger("math_agent")
logging.basicConfig(level=logging.INFO)


def _make_llm(model: str, api_key: str) -> ChatNVIDIA:
    return ChatNVIDIA(model=model, api_key=api_key, temperature=0, max_tokens=1024)


def _works_with_tools(model: str, api_key: str) -> bool:
    """Send one tiny request and check the model is alive AND returns a tool call.
    NVIDIA's model list still includes retired models, so a real call is the only reliable test."""
    try:
        reply = _make_llm(model, api_key).bind_tools(TOOLS).invoke("Use the add tool to add 1 and 2.")
    except Exception as e:  # 404 unknown, 410 retired, 429 rate limit, ...
        log.info("Model %s unavailable: %s", model, str(e).splitlines()[0][:150])
        return False
    if not getattr(reply, "tool_calls", None):
        log.info("Model %s answered without calling a tool; skipping", model)
        return False
    return True


def build_llm() -> ChatNVIDIA:
    api_key = _require("NVIDIA_API_KEY")
    candidates = [m for m in [os.getenv("NVIDIA_MODEL")] + PREFERRED_MODELS if m]
    for model in dict.fromkeys(candidates):  # keeps order, drops duplicates
        if _works_with_tools(model, api_key):
            log.info("Using NVIDIA model: %s", model)
            return _make_llm(model, api_key)
    raise RuntimeError(
        f"None of these NVIDIA models is available with tool calling: {candidates}. "
        "Pick a current model on build.nvidia.com and set NVIDIA_MODEL."
    )


# ---------- Agent ----------
SYSTEM_PROMPT = (
    "You are a math assistant. Always use the tools for arithmetic, one operation "
    "at a time, and never calculate in your head. Reply with the final answer in one "
    "short sentence. If a tool returns an error, explain it plainly."
)

_agent = None


def get_agent():
    """Build the agent once, on first use, so a missing key gives a clear error."""
    global _agent
    if _agent is None:
        _agent = create_agent(
            model=build_llm(),
            tools=TOOLS,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=InMemorySaver(),  # memory per thread_id; cleared on restart
        )
    return _agent


def ask(question: str, thread_id: str = "default") -> str:
    """Send one question to the agent and return its final answer."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    result = get_agent().invoke({"messages": [{"role": "user", "content": question}]}, config)
    answer = result["messages"][-1].content
    # Reasoning models may include their thinking in <think> tags; show only the answer.
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


# ---------- Local chat loop ----------
if __name__ == "__main__":
    print("Math agent (NVIDIA API) ready. Type 'exit' to quit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        try:
            print("Agent:", ask(q, thread_id="cli"))
        except Exception as e:  # auth, network or rate-limit errors
            print("Error:", e)
