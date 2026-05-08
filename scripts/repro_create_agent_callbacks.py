"""Reproducer for the broken-trace bug under langchain.agents.create_agent (1.x).

Run: .venv/bin/python scripts/repro_create_agent_callbacks.py

What this does
--------------
Wires a real LightraceCallbackHandler to a langchain 1.x create_agent run with:
- one trivial tool (echo)
- a FakeMessagesListChatModel scripted to (1) emit a tool call, (2) emit a final
  AIMessage — so the agent loop runs through model → tools → model → END.

It also instruments LightraceCallbackHandler at runtime (monkey-patch, *not*
edits to the SDK source) to log on every callback:
- id(self) — handler instance identity
- run_id, parent_run_id  (what langchain passes us)
- self._trace_name — confirms whether this handler was the user-configured one
- otel_trace.get_current_span() — was an active OTel parent span visible?

After the run, every emitted OTel span is dumped with
trace_id / span_id / parent_span_id / lightrace.* attrs.

We classify the failure mode A/B/C/D from the plan:
- A: handler id differs across callbacks
- B: parent_run_id is None on a child callback
- C: parent run_id present but missing from self._runs
- D: parent linkage correct in our state but OTel span has no parent_span_id
"""

# ruff: noqa: E402  -- imports below intentionally follow sys.path setup

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure the in-tree SDK and tests/conftest are importable regardless of CWD.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from langchain.agents import create_agent
from langchain.agents.middleware.summarization import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from lightrace.integrations.langchain import LightraceCallbackHandler
from lightrace.trace import _set_otel_exporter
from tests.conftest import InMemorySpanExporter, get_span_data


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    """FakeMessagesListChatModel that pretends to support bind_tools.

    create_agent calls model.bind_tools(...) before invoking; the stock fake
    raises NotImplementedError. We just ignore the tools and return self so
    the rest of the agent loop can drive our scripted responses.
    """

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self


# ── 1. OTel test plumbing ───────────────────────────────────────────────

memory_exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(memory_exporter))
tracer = provider.get_tracer("repro")


class _FakeOtelExporter:
    def __init__(self) -> None:
        self.tracer = tracer


_set_otel_exporter(_FakeOtelExporter())


# ── 2. Instrument LightraceCallbackHandler with per-call logging ────────

CALLBACK_LOG: list[dict] = []

_CB_METHODS = (
    "on_chain_start",
    "on_chat_model_start",
    "on_llm_start",
    "on_tool_start",
    "on_chain_end",
    "on_llm_end",
    "on_tool_end",
)


def _wrap(method_name: str):
    orig = getattr(LightraceCallbackHandler, method_name)

    def wrapped(self, *args, **kwargs):
        active = otel_trace.get_current_span()
        active_ctx = active.get_span_context() if active else None
        entry = {
            "method": method_name,
            "handler_id": id(self),
            "trace_name_on_handler": self._trace_name,
            "user_id_on_handler": self._user_id,
            "run_id": str(kwargs.get("run_id", "")),
            "parent_run_id": str(kwargs.get("parent_run_id", "") or ""),
            "active_otel_span_valid": bool(active_ctx and active_ctx.is_valid),
            "active_otel_trace_id": (
                format(active_ctx.trace_id, "032x") if active_ctx and active_ctx.is_valid else None
            ),
            "self_root_run_id": self._root_run_id,
            "runs_known": list(self._runs.keys()),
        }
        CALLBACK_LOG.append(entry)
        return orig(self, *args, **kwargs)

    wrapped.__name__ = method_name
    setattr(LightraceCallbackHandler, method_name, wrapped)


for _name in _CB_METHODS:
    _wrap(_name)


# ── 3. Trivial tool + tool-calling fake model ───────────────────────────


@tool
def echo(text: str) -> str:
    """Echo the given text back."""
    return f"echo: {text}"


# Script the model: first turn → THREE PARALLEL tool calls, second turn → final.
scripted_messages = [
    AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_1",
                "name": "echo",
                "args": {"text": "alpha"},
                "type": "tool_call",
            },
            {
                "id": "call_2",
                "name": "echo",
                "args": {"text": "beta"},
                "type": "tool_call",
            },
            {
                "id": "call_3",
                "name": "echo",
                "args": {"text": "gamma"},
                "type": "tool_call",
            },
        ],
    ),
    AIMessage(content="Done."),
]

model = _ToolCallingFakeModel(responses=scripted_messages)


# ── 4. Build agent and run it ───────────────────────────────────────────

summary_model = _ToolCallingFakeModel(
    responses=[AIMessage(content="(fake summary)")],
)
summarizer = SummarizationMiddleware(
    model=summary_model,
    trigger=("messages", 1),
    keep=("messages", 1),
)
agent = create_agent(model, tools=[echo], middleware=[summarizer])

handler = LightraceCallbackHandler(
    trace_name="repro-trace",
    user_id="u-1",
    session_id="s-1",
)

print(f"[setup] configured handler id = {id(handler)}\n")


async def _run() -> None:
    await agent.ainvoke(
        {"messages": [HumanMessage(content="say hello")]},
        config={"callbacks": [handler]},
    )


asyncio.run(_run())
provider.force_flush()


# ── 5. Dump callback log and span tree ──────────────────────────────────

print("\n========== CALLBACK LOG ==========")
for i, e in enumerate(CALLBACK_LOG):
    print(
        f"#{i:02d} {e['method']:24s} "
        f"hid={e['handler_id']} "
        f"tname={e['trace_name_on_handler']!r:18} "
        f"uid={e['user_id_on_handler']!r:6} "
        f"run={e['run_id'][:8]:8s} "
        f"parent_run={e['parent_run_id'][:8] or '-':8s} "
        f"otel_active={e['active_otel_span_valid']!s:5} "
        f"otel_tid={(e['active_otel_trace_id'] or '-')[:8]} "
        f"root_rid={(e['self_root_run_id'] or '-')[:8] if e['self_root_run_id'] else '-':8s} "
        f"runs#={len(e['runs_known'])}"
    )

print("\n========== SPANS ==========")
spans = memory_exporter.get_finished_spans()
trace_ids: set[str] = set()
roots: list[dict] = []
for sp in spans:
    d = get_span_data(sp)
    trace_ids.add(d["trace_id"])
    is_as_root = d["attributes"].get("lightrace.internal.as_root") == "true"
    if d["parent_span_id"] is None:
        roots.append(d)
    print(
        f"name={d['name']:40s} "
        f"tid={d['trace_id'][:8]} "
        f"sid={d['span_id'][:8]} "
        f"parent={(d['parent_span_id'] or '-')[:8]:8s} "
        f"as_root={is_as_root!s:5} "
        f"trace_name={d['attributes'].get('lightrace.trace.name', '-')!r}"
    )

print("\n========== SUMMARY ==========")
print(f"distinct OTel trace_ids: {len(trace_ids)}  (expected: 1)")
print(f"OTel-root spans (no parent_span_id): {len(roots)}  (expected: 1)")
as_root_attrs = sum(
    1 for sp in spans if (sp.attributes or {}).get("lightrace.internal.as_root") == "true"
)
print(f"spans with AS_ROOT='true': {as_root_attrs}  (expected: 1)")

handler_ids = {e["handler_id"] for e in CALLBACK_LOG}
print(f"distinct handler ids in callbacks: {len(handler_ids)}  (expected: 1)")

trace_names = {e["trace_name_on_handler"] for e in CALLBACK_LOG}
print(f"distinct _trace_name on handlers: {trace_names}  (expected: {{'repro-trace'}})")

# Classify A/B/C/D
print("\n========== CLASSIFICATION ==========")
if len(handler_ids) > 1 or None in trace_names:
    print("CASE A: fresh/uninstrumented handler instance is receiving callbacks.")
elif (
    any(e["parent_run_id"] == "" and e["method"] not in ("on_chain_start",) for e in CALLBACK_LOG)
    or sum(1 for e in CALLBACK_LOG if e["parent_run_id"] == "") > 1
):
    print("CASE B: parent_run_id is None on a child callback.")
elif any(e["parent_run_id"] and e["parent_run_id"] not in e["runs_known"] for e in CALLBACK_LOG):
    print("CASE C: parent_run_id given, but parent run missing from self._runs.")
elif len(trace_ids) > 1:
    print("CASE D: parent linkage correct, but OTel span lost parent_span_id.")
else:
    print("No misbehavior reproduced — single trace, single root, one handler.")
