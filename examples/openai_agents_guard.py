"""Run an offline OpenAI Agents SDK tool guard against synthetic refreshes.

This example uses a scripted model, not a hosted model or API key.
Use an isolated Python 3.12 environment with the checkout installed and
openai-agents==0.30.0 (see the README).
"""
import sys
from importlib.metadata import version

import pandas as pd
from agents import Agent, RunConfig, Runner, ToolGuardrailFunctionOutput
from agents.decorators import tool, tool_input_guardrail
from agents.testing import ScriptedModel, assistant_message, function_call

from datatrusted import SourceReceipt, Validator, check_input, check_sources

BLOCK = "Report unavailable: the current refresh could not be verified."


def replay(run_id, web_rows, expected_calls, *, stale=False, bad_schema=False, repeats=1):
    # The loader owns this snapshot and the terminal receipts. Neither is
    # supplied by the model. Keep it private to the guarded tool for this run.
    rows = pd.DataFrame(
        {"record_id": ["fixture-private-a", "fixture-private-b"], "source": ["audio", "audio"]}
    )
    if bad_schema:
        rows = rows.drop(columns=["record_id"])

    coverage = check_sources(
        rows,
        expected_sources=("audio", "web"),
        run_id=run_id,
        receipts=(
            SourceReceipt("audio", run_id, 2),
            SourceReceipt("web", "older-run" if stale else run_id, web_rows),
        ),
    )
    schema = check_input(
        rows,
        required_columns=("record_id",),
        validator=Validator().unique("record_id"),
    )
    calls = []
    guard_calls = []

    @tool_input_guardrail
    def require_verified_refresh(_):
        guard_calls.append("check")
        if coverage.passed and schema.passed:
            return ToolGuardrailFunctionOutput.allow()
        return ToolGuardrailFunctionOutput.reject_content(BLOCK)

    @tool(tool_input_guardrails=[require_verified_refresh])
    def summarize() -> str:
        """Return the count of rows in the current verified refresh."""
        calls.append("read")
        return f"Verified row count: {len(rows)}"

    # Exercise actual SDK tool dispatch, including repeated calls. The scripted
    # model is only a deterministic test driver; no answer quality is tested.
    script = [[function_call("summarize", {}, call_id=f"call_{i}")] for i in range(repeats)]
    model = ScriptedModel(script + [[assistant_message("Finished the fixture.")]])
    Runner.run_sync(
        Agent(name="Report demo", model=model, tools=[summarize]),
        "Summarize the current refresh.",
        run_config=RunConfig(tracing_disabled=True),
    )
    model.assert_complete()

    assert len(calls) == expected_calls, calls
    assert len(guard_calls) == repeats, guard_calls
    outputs = [
        str(item.get("output"))
        for item in model.last_call.input
        if item.get("type") == "function_call_output"
    ]
    assert len(outputs) == repeats, outputs
    expected = BLOCK if expected_calls == 0 else "Verified row count: 2"
    assert all(expected in output for output in outputs), outputs
    assert all(
        "fixture-private" not in output and "older-run" not in output for output in outputs
    ), outputs
    print(f"{run_id}: guard calls={len(guard_calls)}; consumer calls={len(calls)}")


def main():
    # Install the check only in this standalone demonstration's process.
    # No socket connections should be attempted during these runs.
    attempts = []

    def no_network(event, _args):
        if event == "socket.connect":
            attempts.append(event)
            raise AssertionError("Unexpected network connection")

    sys.addaudithook(no_network)
    replay("web-empty", 0, 1)
    replay("web-timeout", None, 0)
    replay("stale-receipt", 0, 0, stale=True)
    replay("bad-schema", 0, 0, bad_schema=True)
    replay("repeat-verified", 0, 2, repeats=2)
    replay("repeat-blocked", None, 0, repeats=2)
    assert not attempts, attempts
    print("No socket connections attempted.", "SDK", version("openai-agents"),
          "pandas", pd.__version__)


if __name__ == "__main__":
    main()
