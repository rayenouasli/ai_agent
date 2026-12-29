import json

import httpx2
import pytest
from openai import OpenAI

from ai_agent.harness.llm import Message, Usage
from ai_agent.harness.loop import run_loop
from ai_agent.harness.openai_llm import OpenAILLM
from ai_agent.memory.embeddings import OpenAIEmbedder
from ai_agent.tools.orders import GET_ORDER


def response(*output, status="completed"):
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "test-model",
        "status": status,
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 10,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 110,
        },
    }


CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "get_order",
    "arguments": '{"order_id": "A42"}',
    "status": "completed",
}
ANSWER = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "It is blocked.", "annotations": []}],
}


def make_llm(*replies):
    """A real OpenAI client whose HTTP calls are answered locally."""
    sent = []
    queue = list(replies)

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=queue.pop(0))

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = OpenAI(api_key="test", base_url="http://test/v1", http_client=http)
    return OpenAILLM(client, "test-model"), sent


def test_tool_call_round_trip():
    llm, sent = make_llm(response(CALL), response(ANSWER))
    assert run_loop(
        llm, [GET_ORDER], "Where is A42?", instructions="Be brief."
    ) == "It is blocked."

    assert sent[0]["tools"][0]["name"] == "get_order"
    assert sent[0]["store"] is False
    assert sent[0]["instructions"] == "Be brief."
    question, call, result = sent[1]["input"]
    assert question == {"role": "user", "content": "Where is A42?"}
    assert call["call_id"] == result["call_id"] == "call_1"
    assert result["output"] == "blocked: payment pending"


def test_reports_token_usage():
    llm, _ = make_llm(response(ANSWER))
    assert llm.complete([Message("user", "hi")], []).usage == Usage(100, 10)


def test_incomplete_response_is_an_error():
    llm, _ = make_llm(response(status="incomplete"))
    with pytest.raises(RuntimeError, match="incomplete"):
        run_loop(llm, [], "task")


def test_embedder_returns_the_vector():
    def handler(request):
        assert json.loads(request.content)["input"] == "hello"
        data = [{"object": "embedding", "index": 0, "embedding": [0.5, 0.25]}]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        body = {"object": "list", "model": "m", "data": data, "usage": usage}
        return httpx2.Response(200, json=body)

    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    client = OpenAI(api_key="test", base_url="http://test/v1", http_client=http)
    assert OpenAIEmbedder(client).embed("hello") == [0.5, 0.25]
