import pytest

from ai_agent.controller.controller import handle_request
from ai_agent.harness.budget import BudgetedLLM, BudgetExceededError, Limits
from ai_agent.harness.llm import Reply, ToolCall, Usage
from scripted_llm import ScriptedLLM


def test_call_limit():
    inner = ScriptedLLM(*[Reply(text="ok")] * 3)
    llm = BudgetedLLM(inner, Limits(max_calls=2))
    llm.complete([], [])
    llm.complete([], [])
    with pytest.raises(BudgetExceededError, match="call limit"):
        llm.complete([], [])
    assert len(inner.requests) == 2  # the third never reached the LLM


def test_token_limit_counts_input_and_output():
    inner = ScriptedLLM(*[Reply(text="ok", usage=Usage(60, 40))] * 2)
    llm = BudgetedLLM(inner, Limits(max_tokens=100))
    assert llm.complete([], []).text == "ok"  # reaches 100, answer still used
    with pytest.raises(BudgetExceededError, match="Token limit"):
        llm.complete([], [])


def test_time_limit():
    now = 0.0
    inner = ScriptedLLM(*[Reply(text="ok")] * 2)
    llm = BudgetedLLM(inner, Limits(max_seconds=10), clock=lambda: now)
    llm.complete([], [])
    now = 10.0
    with pytest.raises(BudgetExceededError, match="Time limit"):
        llm.complete([], [])


def test_budget_is_shared_and_stops_the_whole_request():
    ask = Reply(tool_calls=[ToolCall("a", "ask_orders", {"task": "Status of A42?"})])
    get = Reply(tool_calls=[ToolCall("b", "get_order", {"order_id": "A42"})])
    llm = ScriptedLLM(ask, get, Reply(text="never sent"))
    # 1 supervisor call + 1 subagent call; the subagent's next call is refused.
    with pytest.raises(BudgetExceededError):
        handle_request(llm, "Where is A42?", Limits(max_calls=2))
    assert len(llm.requests) == 2  # the supervisor did not carry on


def test_each_request_gets_a_fresh_budget():
    llm = ScriptedLLM(Reply(text="one"), Reply(text="two"))
    limits = Limits(max_calls=1)
    assert handle_request(llm, "first", limits) == "one"
    assert handle_request(llm, "second", limits) == "two"
