"""
agent.py — Agentic RAG loop with tool use.

Implements a ReAct-style (Reason + Act) agent that combines:
  - Document retrieval (BM25 or embedding-based)
  - Tool use (calculator, date, web search stub)
  - Safety checks (prompt injection screening on every input)
  - Multi-turn conversation with context window management

The agent can be connected to any LLM via the `llm_fn` parameter:
  - Anthropic Claude (recommended)
  - OpenAI GPT
  - Local models (Ollama, llama.cpp)

Without an LLM, the agent still runs in "retrieval-only" mode —
useful for testing the retrieval and security layers independently.

Architecture (ReAct loop):
  User query → Inject screen → Retrieve context → Build prompt
      → LLM generates Thought + Action → Execute tool → Observe
      → LLM generates final Answer
"""

from __future__ import annotations
import re
import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from .retriever  import RAGRetriever
from .security   import InjectionDetector, SecurityResult


# ── Tool definitions ──────────────────────────────────────────────────────────

def tool_calculator(expr: str) -> str:
    """Evaluate a simple arithmetic expression safely."""
    allowed = set("0123456789+-*/()., ")
    if not all(c in allowed for c in expr):
        return "Error: only arithmetic expressions allowed"
    try:
        result = eval(expr, {"__builtins__": {}})   # noqa: S307
        return str(round(float(result), 6))
    except Exception as e:
        return f"Error: {e}"


def tool_retrieve(query: str, retriever: RAGRetriever) -> str:
    """Retrieve relevant context for a sub-query."""
    results = retriever.retrieve(query, top_k=3)
    if not results:
        return "No relevant documents found."
    parts = []
    for i, (chunk, score) in enumerate(results, 1):
        parts.append(f"[{i}] (score={score:.2f}) {chunk.content[:300]}")
    return "\n\n".join(parts)


def tool_summarise(text: str) -> str:
    """Return first 200 chars as a stub summary (replace with LLM call)."""
    return text[:200] + "..." if len(text) > 200 else text


TOOLS = {
    "calculator": {
        "description": "Evaluate arithmetic: calculator(2 + 2 * 3)",
        "fn": tool_calculator,
    },
    "summarise": {
        "description": "Summarise a passage: summarise(long text here)",
        "fn": tool_summarise,
    },
}


# ── Message / conversation model ──────────────────────────────────────────────

@dataclass
class Message:
    role:    str   # "user" | "assistant" | "system" | "tool"
    content: str


@dataclass
class AgentState:
    messages:    list[Message] = field(default_factory=list)
    tool_calls:  int           = 0
    retrieved:   int           = 0
    blocked:     int           = 0


# ── Agent ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful research assistant with access to a document store.

Available tools:
  calculator(expr) — arithmetic evaluation
  summarise(text)  — summarise a passage
  retrieve(query)  — search the document store for relevant context

Format your response as:
  Thought: <reasoning>
  Action: <tool_name>(<args>)   (if a tool is needed)
  Answer: <final answer>        (when ready to respond)

Always base your answer on retrieved context. If you cannot find relevant
information, say so rather than guessing."""


class RAGAgent:
    """
    ReAct-style agentic RAG system.

    Parameters
    ----------
    retriever : RAGRetriever — the document store
    llm_fn    : callable(messages) → str — your LLM (Claude, GPT, etc.)
                Pass None to run in retrieval-only mode.
    max_steps : maximum ReAct iterations before forcing an answer
    """

    def __init__(
        self,
        retriever:  RAGRetriever,
        llm_fn:     Optional[Callable] = None,
        max_steps:  int = 5,
    ):
        self.retriever = retriever
        self.llm_fn    = llm_fn
        self.max_steps = max_steps
        self.detector  = InjectionDetector()
        self.state     = AgentState()

        # Register retrieve tool with the retriever bound
        TOOLS["retrieve"] = {
            "description": "Search documents: retrieve(your query here)",
            "fn": lambda q: tool_retrieve(q, self.retriever),
        }

    def chat(self, user_input: str) -> dict:
        """
        Process one user turn. Returns a result dict with:
          answer       : final response string
          security     : SecurityResult for the user query
          steps        : number of ReAct iterations
          retrieved    : number of retrieval calls made
        """
        # ── Security gate ──────────────────────────────────────────────────
        sec_result = self.detector.check(user_input, source="query")
        if sec_result.is_injection and sec_result.risk_score >= 0.75:
            self.state.blocked += 1
            return {
                "answer":    "I cannot process this request. "
                             "Potential prompt injection detected.",
                "security":  sec_result,
                "steps":     0,
                "retrieved": 0,
            }

        self.state.messages.append(Message("user", user_input))

        # ── Retrieval-only mode (no LLM) ───────────────────────────────────
        if self.llm_fn is None:
            results  = self.retriever.retrieve(user_input)
            self.state.retrieved += 1
            context  = "\n\n".join(
                f"[{i+1}] {r[0].content[:400]}"
                for i, r in enumerate(results)
            )
            answer = (
                f"Retrieved {len(results)} relevant chunks:\n\n{context}\n\n"
                f"(Connect an LLM via llm_fn= to generate a natural-language answer.)"
            )
            self.state.messages.append(Message("assistant", answer))
            return {"answer": answer, "security": sec_result,
                    "steps": 1, "retrieved": 1}

        # ── ReAct loop ─────────────────────────────────────────────────────
        messages = [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_input},
        ]
        steps      = 0
        n_retrieved = 0

        for _ in range(self.max_steps):
            steps += 1
            response = self.llm_fn(messages)
            messages.append({"role": "assistant", "content": response})

            # Parse tool call
            action_match = re.search(
                r"Action:\s*(\w+)\((.+?)\)", response, re.DOTALL
            )
            if action_match:
                tool_name = action_match.group(1).strip()
                tool_args = action_match.group(2).strip()

                if tool_name in TOOLS:
                    observation = TOOLS[tool_name]["fn"](tool_args)
                    self.state.tool_calls += 1
                    if tool_name == "retrieve":
                        n_retrieved += 1
                        self.state.retrieved += 1
                    messages.append({
                        "role": "user",
                        "content": f"Observation: {observation}",
                    })
                    continue

            # Check for final answer
            if "Answer:" in response:
                answer = response.split("Answer:", 1)[1].strip()
                self.state.messages.append(Message("assistant", answer))
                return {"answer": answer, "security": sec_result,
                        "steps": steps, "retrieved": n_retrieved}

        # Fallback
        fallback = "I was unable to generate a complete answer. Please rephrase."
        return {"answer": fallback, "security": sec_result,
                "steps": steps, "retrieved": n_retrieved}

    def reset(self):
        self.state = AgentState()
