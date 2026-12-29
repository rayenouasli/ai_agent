"""Vector search needs a real Redis: docker compose up -d --wait"""

import uuid

import pytest
from fakeredis import FakeRedis
from redis import ConnectionError as RedisConnectionError
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from ai_agent.controller.controller import handle_request
from ai_agent.harness.llm import Reply
from ai_agent.memory.episodic import MAX_RESULTS, EpisodicMemory
from ai_agent.memory.session import Session
from scripted_llm import ScriptedLLM

ORDER, ORDER_LIKE, REFUND = [1.0, 0.0], [0.9, 0.1], [0.0, 1.0]


class FakeEmbedder:
    dimensions = 2

    def embed(self, text):
        return REFUND if "refund" in text else ORDER


@pytest.fixture
def memory_for():
    """Builds memories in a namespace of their own, deleted after the test."""
    redis = Redis(socket_connect_timeout=1, retry=Retry(NoBackoff(), 0))
    try:
        redis.ping()
    except RedisConnectionError:
        pytest.skip("Redis is not running")
    namespace = f"test-{uuid.uuid4()}"
    yield lambda user: EpisodicMemory(redis, FakeEmbedder(), user, namespace)
    for key in redis.scan_iter(f"{namespace}:*"):
        redis.delete(key)
    if f"idx:{namespace}".encode() in redis.execute_command("FT._LIST"):
        redis.ft(f"idx:{namespace}").dropindex()


def test_recalls_similar_episodes_only(memory_for):
    memory = memory_for("alice")
    memory.remember(ORDER, "Where is A42?", "Blocked")
    memory.remember(REFUND, "refund?", "No")
    assert [e.answer for e in memory.recall(ORDER_LIKE)] == ["Blocked"]


def test_users_never_see_each_other(memory_for):
    memory_for("alice").remember(ORDER, "Where is A42?", "Blocked")
    assert memory_for("bob").recall(ORDER) == []
    assert memory_for("*").recall(ORDER) == []
    assert memory_for("x} | @user:{*").recall(ORDER) == []


def test_returns_the_closest_first_up_to_the_limit(memory_for):
    memory = memory_for("alice")
    for i in range(MAX_RESULTS + 2):
        memory.remember([1.0, i / 10], f"q{i}", f"a{i}")
    answers = [e.answer for e in memory.recall(ORDER)]
    assert answers == [f"a{i}" for i in range(MAX_RESULTS)]


def test_past_episode_reaches_the_supervisor(memory_for):
    llm = ScriptedLLM(Reply(text="A42 is blocked."), Reply(text="Still blocked."))
    handle_request(llm, "Where is A42?", episodic=memory_for("alice"))
    handle_request(llm, "Any news on A42?", episodic=memory_for("alice"))
    assert len(llm.requests[0].messages) == 1  # nothing to recall yet
    background, question = llm.requests[1].messages
    assert "Answer: A42 is blocked." in background.content
    assert question.content == "Any news on A42?"


def test_request_works_when_episodic_memory_is_down(caplog):
    down = Redis(port=1, retry=Retry(NoBackoff(), 0))
    memory = EpisodicMemory(down, FakeEmbedder(), "alice")
    assert handle_request(ScriptedLLM(Reply(text="ok")), "hi", episodic=memory) == "ok"
    assert "past episodes unavailable" in caplog.text


def test_same_session_name_is_separate_per_user():
    redis = FakeRedis()
    Session(redis, "demo", "alice").save("q", "a")
    assert len(Session(redis, "demo", "alice").load()) == 2
    assert Session(redis, "demo", "bob").load() == []
    assert Session(redis, "demo").load() == []
