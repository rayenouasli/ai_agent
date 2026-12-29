import logging
from dataclasses import replace

import pytest

from ai_agent.controller.controller import handle_request
from ai_agent.harness.llm import FakeLLM, Reply, ToolCall, Usage
from ai_agent.harness.loop import StepLimitError, run_loop
from ai_agent.tools.orders import GET_ORDER


class ScriptedLLM:
    """Returns the given replies in order and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.messages = []
        self.tools = []

    def complete(self, messages, tools):
        self.messages = list(messages)
        self.tools = tools
        return self.replies.pop(0)


def test_request_goes_through_all_layers():
    answer = handle_request(FakeLLM(), "Where is order A42?")
    assert answer == "Result: blocked: payment pending"


def test_llm_receives_the_tools():
    llm = ScriptedLLM(Reply(text="hi"))
    run_loop(llm, [GET_ORDER], "task")
    assert llm.tools == [GET_ORDER]


def test_each_result_carries_its_call_id():
    calls = [
        ToolCall("a", "get_order", {"order_id": "A42"}),
        ToolCall("b", "get_order", {"order_id": "Z99"}),
    ]
    llm = ScriptedLLM(Reply(tool_calls=calls), Reply(text="done"))
    assert run_loop(llm, [GET_ORDER], "task") == "done"
    results = [(m.tool_call_id, m.content) for m in llm.messages if m.role == "tool"]
    assert results == [("a", "blocked: payment pending"), ("b", "order not found")]


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("a", "missing", {}),
        ToolCall("a", "get_order", {"wrong_arg": "A42"}),
    ],
)
def test_tool_failures_are_reported_to_the_llm(call):
    llm = ScriptedLLM(Reply(tool_calls=[call]), Reply(text="recovered"))
    assert run_loop(llm, [GET_ORDER], "task") == "recovered"
    assert llm.messages[-1].is_error
    assert llm.messages[-1].tool_call_id == "a"


def test_loop_stops_at_step_limit():
    call = ToolCall("a", "get_order", {"order_id": "A42"})
    llm = ScriptedLLM(*[Reply(tool_calls=[call])] * 2)
    with pytest.raises(StepLimitError):
        run_loop(llm, [GET_ORDER], "task", max_steps=2)


def test_logs_each_step_and_total_tokens(caplog):
    caplog.set_level(logging.INFO, logger="ai_agent")
    call = ToolCall("a", "get_order", {"order_id": "A42"})
    llm = ScriptedLLM(
        Reply(tool_calls=[call], usage=Usage(100, 10)),
        Reply(text="done", usage=Usage(150, 20)),
    )
    run_loop(llm, [GET_ORDER], "task")
    assert caplog.messages == [
        "step 1: 1 tool call(s), tokens in=100 out=10",
        "  get_order({'order_id': 'A42'}) -> blocked: payment pending",
        "step 2: 0 tool call(s), tokens in=150 out=20",
        "done in 2 step(s), total tokens in=250 out=30",
    ]


def test_long_tool_results_are_shortened_in_logs_only(caplog):
    caplog.set_level(logging.INFO, logger="ai_agent")
    tool = replace(GET_ORDER, run=lambda order_id: "x" * 5000)
    call = ToolCall("a", "get_order", {"order_id": "A42"})
    llm = ScriptedLLM(Reply(tool_calls=[call]), Reply(text="done"))
    run_loop(llm, [tool], "task")
    assert max(len(message) for message in caplog.messages) < 300
    assert len(llm.messages[-1].content) == 5000
