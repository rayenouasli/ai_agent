"""Episodic memory: find a user's similar past requests by meaning."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from redis import Redis
from redis.commands.search.field import TagField
from redis.commands.search.query import Query

from ai_agent.memory.embeddings import Embedder
from ai_agent.memory.keys import user_key
from ai_agent.redis_util import ensure_index, pack

MAX_RESULTS = 3
MAX_DISTANCE = 0.6  # cosine distance, 0 = same meaning; tune on real requests
TTL_SECONDS = 90 * 24 * 60 * 60


@dataclass(frozen=True)
class Episode:
    date: str
    question: str
    answer: str


class EpisodicMemory:
    def __init__(
        self,
        redis: Redis,
        embedder: Embedder,
        user_id: str,
        namespace: str = "episode",
    ) -> None:
        self._redis = redis
        self._embedder = embedder
        self._user = user_key(user_id)
        self._namespace = namespace
        self._index = f"idx:{namespace}"

    def embed(self, text: str) -> list[float]:
        return self._embedder.embed(text)

    def recall(self, vector: list[float]) -> list[Episode]:
        """The user's closest past episodes, most similar first."""
        self._ensure_index()
        query = (
            # Filter by user first, then search only among that user's episodes.
            Query(f"(@user:{{{self._user}}})=>[KNN {MAX_RESULTS} @embedding $v AS distance]")
            .sort_by("distance")
            .return_fields("date", "question", "answer", "distance")
            .dialect(2)
        )
        found = self._redis.ft(self._index).search(query, {"v": pack(vector)})
        return [
            Episode(doc.date, doc.question, doc.answer)
            for doc in found.docs
            if float(doc.distance) <= MAX_DISTANCE
        ]

    def remember(self, vector: list[float], question: str, answer: str) -> None:
        self._ensure_index()  # so the episode can be found immediately
        key = f"{self._namespace}:{uuid.uuid4()}"
        with self._redis.pipeline() as pipe:
            pipe.hset(
                key,
                mapping={
                    "user": self._user,
                    "date": datetime.now(UTC).date().isoformat(),
                    "question": question,
                    "answer": answer,
                    "embedding": pack(vector),
                },
            )
            pipe.expire(key, TTL_SECONDS)
            pipe.execute()

    def _ensure_index(self) -> None:
        ensure_index(
            self._redis,
            self._index,
            f"{self._namespace}:",
            self._embedder.dimensions,
            [TagField("user")],
        )
