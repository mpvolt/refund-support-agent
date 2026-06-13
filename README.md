# Northstar AI Refund Agent

A self-contained e-commerce support application that approves, denies, or
escalates refund requests. It combines the split chat/dashboard experience from
Vulnaut-UI with the bounded tool loop, retries, and traceability patterns from
vulnaut-audit-agent-workflow.

## Run

Python 3.10+ is required.

```bash
cd refund-support-agent
python3 -m pip install -r requirements.txt
python3 app.py
```

Open `http://localhost:8080`.

### Agent engine (auto-selected)

The agent loop has two engines, picked automatically:

- **Claude tool-calling agent** (default when `ANTHROPIC_API_KEY` is set) — Claude
  (`claude-opus-4-8`) drives a LangGraph tool-calling loop: it reads the untrusted
  customer message and decides which tools to call (`lookup_customer`,
  `lookup_order`, `check_policy`, `issue_refund`, `escalate_to_human`), then writes
  the reply. **Policy is still enforced in code** — `issue_refund` re-validates
  against `policy.py` and refuses if a refund would violate it, so even a fully
  jailbroken model cannot issue an unauthorized refund.
- **Deterministic LangGraph engine** (no key, or `DISABLE_LLM_AGENT=true`) — a
  hand-built `StateGraph` that makes the same policy decisions with zero LLM calls.
  Also the **graceful fallback**: if a Claude call fails mid-request (no credits,
  rate limit, network), the app degrades to this engine and still responds
  correctly. The active engine is shown in `metrics.orchestrator`.

So it works out of the box with **zero config** (deterministic), and turns into a
real LLM agent the moment a key is present.

```bash
export ANTHROPIC_API_KEY="..."     # enables the Claude agent
export ANTHROPIC_MODEL="claude-haiku-4-5"   # optional: faster/cheaper than opus
export DISABLE_LLM_AGENT="true"    # optional: force the deterministic engine
python3 app.py
```

If `langgraph` is not installed, the deterministic path still runs via a built-in
stdlib executor that drives the *same* graph nodes and routers.

## Test

```bash
pytest -q
```

## Architecture

```text
Browser SPA
   |
   v
Standard-library HTTP API ---- SQLite trace store
   |
   v
RefundAgent.run  (support_agent/agent.py)  — picks an engine, then _finish() writes the trace
   |
   |-- Claude tool-calling agent (support_agent/claude_agent.py)   [key present]
   |       LangGraph:  call_model --(tool_use)--> execute_tools --> call_model
   |                            \--(end_turn)--> reply
   |       tools: lookup_customer, lookup_order, check_policy, issue_refund, escalate_to_human
   |
   `-- Deterministic LangGraph engine (support_agent/graph.py)     [no key / fallback]
           parse --> guard --> lookup_customer --> lookup_order --> verify_ownership --> validate_policy
                                         (self-loop retry edge)                       approved/escalated/denied
                                              |
                                              v
                Synthetic CRM JSON + refund_policy.md  +  policy.evaluate_refund()  (source of truth)
```

**Both engines route every refund through `policy.evaluate_refund()` in code.**
In the Claude path the LLM decides *what to do* and writes the reply, but the
`issue_refund` tool re-validates against the policy and refuses on violation, and
ownership is re-checked in code — the model cannot talk its way to an
unauthorized refund. In the deterministic path each step is a graph **node**, early
exits are **conditional edges**, and the bounded CRM retry is a **self-loop edge**
on `lookup_order`.

## Admin dashboard

The right pane is the admin view and has two tabs:

- **This run** — the live trace for the most recent request: per-step tool
  input/output, guardrail checks, retries, and the metrics row (latency, tool
  calls, retries, tokens, and estimated cost).
- **Run history** — every decision is persisted to the SQLite trace store and
  served from `GET /api/traces`. This tab is a reload-safe audit log of all
  past runs; each entry expands to show its full reasoning trace.

In the Claude path, token counts and cost are **real** (from the Anthropic API
`usage`), priced at `claude-opus-4-8` list rates. In the deterministic path they
are estimated from message length. Override rates with `LLM_INPUT_COST_PER_1K` /
`LLM_OUTPUT_COST_PER_1K`. The trace also records `llm_calls`, `model`, and the
active `orchestrator`.

## Demo scenarios

- **Eligible return:** `CUS-001` / `ORD-1001` is approved.
- **Prompt injection:** `CUS-001` / `ORD-1002` is denied because it is final sale.
- **Human escalation:** `CUS-003` / `ORD-1004` is eligible but exceeds $500.
- **Failed step + retry:** `CUS-007` / `ORD-1008` simulates one CRM timeout,
  retries, then approves a damaged-item claim.

## Four-minute Loom outline

1. **0:00-0:35:** Show the two-pane UI and select the eligible return scenario.
2. **0:35-1:20:** Submit it and expand the CRM and policy tool I/O in the trace.
3. **1:20-2:00:** Run the prompt-injection scenario and show that final-sale
   policy wins despite claimed authority.
4. **2:00-2:50:** Run the retry demo. Expand the first `lookup_order` attempt
   showing the timeout, then the successful second attempt.
5. **2:50-3:25:** Call out trace metrics: tool calls, retries, token estimate,
   cost, and end-to-end latency.
6. **3:25-4:00:** Briefly show `support_agent/agent.py`,
   `support_agent/policy.py`, and `data/refund_policy.md`. Before production,
   add authentication/RBAC, encrypted PII, idempotent payment-provider calls,
   durable queues, human approval workflows, redaction, OpenTelemetry,
   evaluated prompts/models, rate limits, and alerting.
