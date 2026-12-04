import json

import pytest

from agents import Agent, RunConfig, Runner, RunState, UserError, function_tool, handoff
from agents.extensions import handoff_filters
from agents.result import RunResult, RunResultStreaming
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_run_state_from_json_allows_completed_tool_removed_by_handoff_filter(
    streamed: bool,
) -> None:
    @function_tool
    def lookup_order(order_id: str) -> str:
        return f"order {order_id}: paid"

    @function_tool(needs_approval=True)
    def issue_refund(order_id: str) -> str:
        return f"Refund issued for {order_id}."

    model = ScriptedModel(
        [
            ModelStep(
                output=[
                    function_call("lookup_order", '{"order_id": "A1"}', call_id="call_lookup"),
                    function_call("transfer_to_refunds", "{}", call_id="call_handoff"),
                ]
            ),
            ModelStep(
                output=[
                    function_call("issue_refund", '{"order_id": "A1"}', call_id="call_refund"),
                ]
            ),
            ModelStep(output=[assistant_message("Refund issued.")]),
        ]
    )

    refunds = Agent(name="Refunds", model=model, tools=[issue_refund])
    triage = Agent(
        name="Triage",
        model=model,
        tools=[lookup_order],
        handoffs=[handoff(refunds, input_filter=handoff_filters.remove_all_tools)],
    )
    config = RunConfig(tracing_disabled=True)

    paused: RunResult | RunResultStreaming
    if streamed:
        paused = Runner.run_streamed(triage, "Refund order A1", run_config=config)
        async for _ in paused.stream_events():
            pass
    else:
        paused = await Runner.run(triage, "Refund order A1", run_config=config)

    stored = json.loads(json.dumps(paused.to_state().to_json()))
    restored = await RunState.from_json(triage, stored)
    for interruption in restored.get_interruptions():
        restored.approve(interruption)

    resumed: RunResult | RunResultStreaming
    if streamed:
        resumed = Runner.run_streamed(triage, restored, run_config=config)
        async for _ in resumed.stream_events():
            pass
    else:
        resumed = await Runner.run(triage, restored, run_config=config)

    assert resumed.final_output == "Refund issued."


@pytest.mark.asyncio
async def test_run_state_from_json_rejects_retained_completed_tool_missing_output() -> None:
    @function_tool
    def lookup_order(order_id: str) -> str:
        return f"order {order_id}: paid"

    @function_tool(needs_approval=True)
    def issue_refund(order_id: str) -> str:
        return f"Refund issued for {order_id}."

    model = ScriptedModel(
        [
            ModelStep(
                output=[
                    function_call("lookup_order", '{"order_id": "A1"}', call_id="call_lookup"),
                    function_call("issue_refund", '{"order_id": "A1"}', call_id="call_refund"),
                ]
            ),
        ]
    )
    agent = Agent(name="Agent", model=model, tools=[lookup_order, issue_refund])
    paused = await Runner.run(agent, "Refund order A1", run_config=RunConfig(tracing_disabled=True))

    def without_lookup_output(items: list[dict[str, object]]) -> list[dict[str, object]]:
        return [
            item
            for item in items
            if not (
                item.get("type") == "tool_call_output_item"
                and isinstance(raw := item.get("raw_item"), dict)
                and raw.get("call_id") == "call_lookup"
            )
        ]

    stored = json.loads(json.dumps(paused.to_state().to_json()))
    stored["generated_items"] = without_lookup_output(stored["generated_items"])
    if isinstance(stored.get("session_items"), list):
        stored["session_items"] = without_lookup_output(stored["session_items"])
    if isinstance(stored.get("last_processed_response"), dict):
        stored["last_processed_response"]["new_items"] = without_lookup_output(
            stored["last_processed_response"]["new_items"]
        )

    with pytest.raises(
        UserError,
        match="RunState completed tool invocation does not match a restored tool call and output.",
    ):
        await RunState.from_json(agent, stored)
