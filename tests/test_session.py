import pytest
from fakeredis import FakeRedis
from redis import ConnectionError as RedisConnectionError

from ai_agent.controller.controller import handle_request
from ai_agent.harness.budget import BudgetExceededError, Limits
from ai_agent.harness.llm import Reply
from ai_agent.memory.session import MAX_EXCHANGES, TTL_SECONDS, Session
from scripted_llm import ScriptedLLM


@pytest.fixture
def redis():
    return FakeRedis()


def contents(messages):
    return [(m.role, m.content) for m in messages]


def test_second_request_sees_the_first(redis):
    llm = ScriptedLLM(Reply(text="A42 is blocked."), Reply(text="No refund needed."))
    handle_request(llm, "Where is A42?", session=Session(redis, "demo"))
    handle_request(llm, "Can I get a refund for it?", session=Session(redis, "demo"))
    assert contents(llm.requests[1].messages) == [
        ("user", "Where is A42?"),
        ("assistant", "A42 is blocked."),
        ("user", "Can I get a refund for it?"),
    ]


def test_sessions_are_separate(redis):
    Session(redis, "one").save("q", "a")
    assert Session(redis, "two").load() == []


def test_keeps_only_recent_exchanges_and_expires(redis):
    session = Session(redis, "demo")
    for i in range(MAX_EXCHANGES + 2):
        session.save(f"q{i}", f"a{i}")
    messages = session.load()
    assert len(messages) == MAX_EXCHANGES * 2
    assert messages[0].content == "q2"
    assert 0 < redis.ttl("session:demo") <= TTL_SECONDS


def test_failed_request_is_not_saved(redis):
    session = Session(redis, "demo")
    with pytest.raises(BudgetExceededError):
        handle_request(ScriptedLLM(), "hi", Limits(max_calls=0), session)
    assert session.load() == []


def test_answer_is_returned_even_if_saving_fails(redis, monkeypatch):
    session = Session(redis, "demo")

    def fail(question, answer):
        raise RedisConnectionError("down")

    monkeypatch.setattr(session, "save", fail)
    assert handle_request(ScriptedLLM(Reply(text="ok")), "hi", session=session) == "ok"
