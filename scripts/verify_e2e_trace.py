"""End-to-end verification: send langchain create_agent traces to the live
local backend and assert the database stores ONE trace with many obs.

Run:  .venv/bin/python scripts/verify_e2e_trace.py

This is the Phase-5 verification of the broken-trace fix.  Without the
fix, langchain 1.x's __pregel_push (parallel tool execution) caused each
tool call to land on its own OTel trace_id, producing many single-obs
traces in the DB.  After the fix, each agent.ainvoke() should produce
exactly ONE trace whose `observation_count` equals the number of nodes
that fired callbacks.

Requires:
  - lightrace stack running (postgres on 5435, backend on 3002)
  - demo API keys (pk-lt-demo / sk-lt-demo)
"""

# ruff: noqa: E402  -- imports below intentionally follow env setup

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Force the SDK to talk to the local backend on 3002 with demo creds.
os.environ.setdefault("LIGHTRACE_PUBLIC_KEY", "pk-lt-demo")
os.environ.setdefault("LIGHTRACE_SECRET_KEY", "sk-lt-demo")
os.environ.setdefault("LIGHTRACE_HOST", "http://localhost:3002")

from langchain.agents import create_agent
from langchain.agents.middleware.summarization import SummarizationMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from lightrace import Lightrace
from lightrace.integrations.langchain import LightraceCallbackHandler


class _ToolCallingFakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self


@tool
def echo(text: str) -> str:
    """Echo the given text back."""
    return f"echo: {text}"


# Force three parallel tool calls so we exercise the langgraph
# __pregel_push path that broke production tracing.
scripted_messages = [
    AIMessage(
        content="",
        tool_calls=[
            {"id": f"call_{i}", "name": "echo", "args": {"text": t}, "type": "tool_call"}
            for i, t in enumerate(("alpha", "beta", "gamma"))
        ],
    ),
    AIMessage(content="Done."),
]


async def main() -> str:
    client = Lightrace(dev_server=False)  # ingest only; no dev-server needed

    summarizer = SummarizationMiddleware(
        model=_ToolCallingFakeModel(responses=[AIMessage(content="(fake summary)")]),
        trigger=("messages", 1),
        keep=("messages", 1),
    )
    agent = create_agent(
        _ToolCallingFakeModel(responses=scripted_messages),
        tools=[echo],
        middleware=[summarizer],
    )

    handler = LightraceCallbackHandler(
        client=client,
        trace_name="e2e-verify",
        user_id="e2e-user",
        session_id="e2e-session",
    )
    print(f"[run] handler={id(handler)} host={os.environ['LIGHTRACE_HOST']}")

    await agent.ainvoke(
        {"messages": [HumanMessage(content="say hello")]},
        config={"callbacks": [handler]},
    )
    client.flush()
    client.shutdown()
    assert handler.last_trace_id is not None
    return handler.last_trace_id


def _psql(query: str) -> str:
    proc = subprocess.run(
        [
            "psql",
            "-h",
            "localhost",
            "-p",
            "5435",
            "-U",
            "lightrace",
            "-d",
            "lightrace",
            "-AtX",
            "-c",
            query,
        ],
        env={**os.environ, "PGPASSWORD": "lightrace"},
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psql failed: {proc.stderr}")
    return proc.stdout.strip()


def verify(trace_id: str) -> None:
    # Backend processes spans in batches; give it a beat.
    deadline = time.time() + 10
    obs_count = 0
    while time.time() < deadline:
        raw = _psql(f"SELECT observation_count FROM traces WHERE id = '{trace_id}';")
        if raw:
            obs_count = int(raw)
            if obs_count > 0:
                break
        time.sleep(0.5)

    # Pull the actual rows for inspection.
    obs_rows = _psql(
        f"""SELECT id, name, type, COALESCE(parent_observation_id, '-') FROM observations
            WHERE trace_id = '{trace_id}' ORDER BY start_time;"""
    )
    trace_meta = _psql(
        f"""SELECT name, observation_count, COALESCE(user_id, '-'),
                   COALESCE(session_id, '-')
            FROM traces WHERE id = '{trace_id}';"""
    )

    print(f"\n[trace_id]      {trace_id}")
    print(f"[trace meta]    {trace_meta}")
    print(f"[observations]\n{obs_rows}")

    # Assert: trace exists, has multiple observations, has expected fields.
    name, obs_count_str, user_id, session_id = trace_meta.split("|")
    assert name == "e2e-verify", f"trace name '{name}' != 'e2e-verify'"
    assert int(obs_count_str) >= 5, (
        f"observation_count {obs_count_str} too low — orphan traces likely happening"
    )
    assert user_id == "e2e-user", f"user_id '{user_id}' lost"
    assert session_id == "e2e-session", f"session_id '{session_id}' lost"

    # Assert: NO single-obs traces created in the last 30s with these names.
    orphan_check = _psql(
        """SELECT COUNT(*) FROM traces
           WHERE created_at > NOW() - INTERVAL '30 seconds'
             AND observation_count = 1
             AND name IN ('echo', '_ToolCallingFakeModel');"""
    )
    assert orphan_check == "0", f"{orphan_check} orphan single-obs trace(s) leaked — fix incomplete"
    print("\n[verify] PASS: single trace, multi-obs, no orphan tools/models.")


if __name__ == "__main__":
    trace_id = asyncio.run(main())
    verify(trace_id)
