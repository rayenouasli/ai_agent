"""Episodic memory: find a user's similar past requests by meaning."""

import struct
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from redis import Redis, ResponseError
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from ai_agent.memory.embeddings import Embedder
from ai_agent.memory.keys import user_key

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
        found = self._redis.ft(self._index).search(query, {"v": _pack(vector)})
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
                    "embedding": _pack(vector),
                },
            )
            pipe.expire(key, TTL_SECONDS)
            pipe.execute()

    def _ensure_index(self) -> None:
        fields = [
            TagField("user"),
            VectorField(
                "embedding",
                "FLAT",  # exact search; switch to HNSW for very large stores
                {
                    "TYPE": "FLOAT32",
                    "DIM": self._embedder.dimensions,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        ]
        definition = IndexDefinition(
            prefix=[f"{self._namespace}:"], index_type=IndexType.HASH
        )
        try:
            self._redis.ft(self._index).create_index(fields, definition=definition)
        except ResponseError as error:
            if "already exists" not in str(error).lower():
                raise


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)
