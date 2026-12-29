"""Replies are scripted, so these test the wiring, not the LLM's choices."""

from ai_agent.harness.llm import Reply, ToolCall
from scripted_llm import ScriptedLLM, handle_request


def call(tool, **args):
    return Reply(tool_calls=[ToolCall("id", tool, args)])


def test_one_subagent():
    llm = ScriptedLLM(
        call("ask_orders", task="Status of A42?"),  # supervisor
        call("get_order", order_id="A42"),  # orders
        Reply(text="A42 is blocked."),  # orders
        Reply(text="Your order is blocked."),  # supervisor
    )
    assert handle_request(llm, "Where is A42?") == "Your order is blocked."

    supervisor, orders, _, final = llm.requests
    assert supervisor.tool_names == ["ask_orders", "ask_refunds"]
    assert orders.tool_names == ["get_order"]
    assert orders.instructions != supervisor.instructions
    # The subagent sees only its task; the supervisor sees only its answer.
    assert [m.content for m in orders.messages] == ["Status of A42?"]
    assert [m.content for m in final.messages if m.role == "tool"] == [
        "A42 is blocked."
    ]


def test_two_subagents():
    llm = ScriptedLLM(
        call("ask_orders", task="Status of A42?"),
        call("get_order", order_id="A42"),
        Reply(text="Blocked, payment pending."),
        call("ask_refunds", task="Refund an order with payment pending?"),
        call("search_docs", query="pending payment"),
        Reply(text="Nothing to refund yet."),
        Reply(text="Not charged, so no refund is needed."),
    )
    answer = handle_request(llm, "A42 is blocked, can I get a refund?")
    assert answer == "Not charged, so no refund is needed."
    assert llm.requests[4].tool_names == ["search_docs"]
    found = llm.requests[5].messages[-1].content
    assert found == "[refunds.md] Refunds > Window\nWithin 30 days."
    results = [m.content for m in llm.requests[-1].messages if m.role == "tool"]
    assert results == ["Blocked, payment pending.", "Nothing to refund yet."]


def test_supervisor_recovers_when_a_subagent_fails():
    stuck = [call("get_order", order_id="A42")] * 5  # hits the step limit
    llm = ScriptedLLM(
        call("ask_orders", task="Status of A42?"),
        *stuck,
        Reply(text="I could not check your order."),
    )
    answer = handle_request(llm, "Where is A42?")
    assert answer == "I could not check your order."
    assert llm.requests[-1].messages[-1].is_error
