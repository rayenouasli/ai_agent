"""Session memory: the recent questions and answers of one conversation."""

import json

from redis import Redis

from ai_agent.harness.llm import Message

MAX_EXCHANGES = 10  # one exchange = a question and its answer
TTL_SECONDS = 24 * 60 * 60  # Redis deletes a session after a day without activity


class Session:
    def __init__(self, redis: Redis, session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("Empty session ID")
        self._redis = redis
        self._key = f"session:{session_id}"

    def load(self) -> list[Message]:
        messages = []
        for raw in self._redis.lrange(self._key, 0, -1):
            exchange = json.loads(raw)
            messages.append(Message("user", exchange["question"]))
            messages.append(Message("assistant", exchange["answer"]))
        return messages

    def save(self, question: str, answer: str) -> None:
        exchange = json.dumps({"question": question, "answer": answer})
        with self._redis.pipeline() as pipe:  # all three commands or none
            pipe.rpush(self._key, exchange)
            pipe.ltrim(self._key, -MAX_EXCHANGES, -1)
            pipe.expire(self._key, TTL_SECONDS)
            pipe.execute()
