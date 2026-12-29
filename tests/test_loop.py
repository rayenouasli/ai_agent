import pytest

from ai_agent.controller.controller import handle_request
from ai_agent.harness.llm import FakeLLM, Reply, ToolCall
from ai_agent.harness.loop import StepLimitError, run_loop


def test_request_goes_through_all_layers():
    answer = handle_request(FakeLLM(), "Where is order A42?")
    assert answer == "Result: blocked: payment pending"


def test_loop_stops_at_step_limit():
    class Stuck:
        def complete(self, messages):
            return Reply(tool_call=ToolCall("missing", {}))

    with pytest.raises(StepLimitError):
        run_loop(Stuck(), {}, "task", max_steps=2)
