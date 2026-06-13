"""LangGraph orchestration layer for the refund agent.

The refund pipeline is expressed as a `StateGraph`: every step the agent takes
is a node, early exits are conditional edges to a terminal response node, and
the bounded CRM retry is a self-loop edge on `lookup_order`.

Node *implementations* live on ``RefundAgent`` (they need the CRM tools and
policy validator); this module owns only the graph *topology*. The same topology
data also drives a tiny standard-library fallback executor, so the app still
runs if ``langgraph`` is not installed — with zero duplicated routing logic.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

try:
    from langgraph.graph import END, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the dependency
    END = "__end__"
    StateGraph = None  # type: ignore[assignment]
    LANGGRAPH_AVAILABLE = False


class RefundState(TypedDict, total=False):
    """Shared state threaded through every node of the refund graph."""

    message: str
    customer_id: Optional[str]
    order_id: Optional[str]
    # `steps` accumulates across nodes; the add-reducer concatenates each
    # node's emitted trace step(s) instead of overwriting.
    steps: Annotated[list, operator.add]
    customer: Optional[dict]
    order: Optional[dict]
    order_owner_id: Optional[str]
    order_attempts: int
    order_missing: bool
    ownership_ok: bool
    decision: dict
    outcome: str
    response: str


# --- Topology -------------------------------------------------------------
# Declared once as data so the LangGraph builder and the fallback executor
# stay in lockstep. Node name -> agent method is `_node_<name>`.

ENTRY = "parse"

DIRECT_EDGES: dict[str, str] = {"parse": "guard"}

# node -> (router method name, {router return value: next node})
CONDITIONAL_EDGES: dict[str, tuple[str, dict[str, str]]] = {
    "guard": (
        "_route_after_guard",
        {"selection": "respond_needs_selection", "continue": "lookup_customer"},
    ),
    "lookup_customer": (
        "_route_after_customer",
        {"missing": "respond_no_customer", "continue": "lookup_order"},
    ),
    "lookup_order": (
        "_route_after_order",
        {"retry": "lookup_order", "missing": "respond_no_order", "continue": "verify_ownership"},
    ),
    "verify_ownership": (
        "_route_after_ownership",
        {"blocked": "respond_ownership", "continue": "validate_policy"},
    ),
    "validate_policy": (
        "_route_after_policy",
        {"approved": "issue_refund", "escalated": "escalate", "denied": "deny"},
    ),
}

ALL_NODES = (
    ["parse", "guard", "lookup_customer", "lookup_order", "verify_ownership", "validate_policy"]
    + ["issue_refund", "escalate", "deny"]
    + ["respond_needs_selection", "respond_no_customer", "respond_no_order", "respond_ownership"]
)

TERMINAL_NODES = {
    "issue_refund",
    "escalate",
    "deny",
    "respond_needs_selection",
    "respond_no_customer",
    "respond_no_order",
    "respond_ownership",
}


def build_refund_graph(agent: Any):
    """Compile the refund pipeline into a LangGraph ``StateGraph``."""
    if not LANGGRAPH_AVAILABLE:  # pragma: no cover - guarded by caller
        raise RuntimeError("langgraph is not installed")

    graph = StateGraph(RefundState)
    for name in ALL_NODES:
        graph.add_node(name, getattr(agent, f"_node_{name}"))

    graph.set_entry_point(ENTRY)
    for src, dst in DIRECT_EDGES.items():
        graph.add_edge(src, dst)
    for src, (router_name, mapping) in CONDITIONAL_EDGES.items():
        graph.add_conditional_edges(src, getattr(agent, router_name), mapping)
    for terminal in TERMINAL_NODES:
        graph.add_edge(terminal, END)

    return graph.compile()


def run_fallback(agent: Any, state: RefundState) -> RefundState:
    """Drive the same nodes/routers without LangGraph (stdlib-only fallback)."""
    state.setdefault("steps", [])
    node = ENTRY
    for _ in range(64):  # guard against runaway loops
        update = getattr(agent, f"_node_{node}")(state)
        for key, value in update.items():
            if key == "steps":
                state["steps"] = state.get("steps", []) + value
            else:
                state[key] = value
        if node in TERMINAL_NODES:
            break
        if node in DIRECT_EDGES:
            node = DIRECT_EDGES[node]
        else:
            router_name, mapping = CONDITIONAL_EDGES[node]
            node = mapping[getattr(agent, router_name)(state)]
    return state
