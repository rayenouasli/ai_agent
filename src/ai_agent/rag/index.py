"""Hybrid document search: by meaning and by keywords, then combined."""

import re
from typing import Any, Protocol

from redis import Redis
from redis.commands.search.field import TextField
from redis.commands.search.query import Query

from ai_agent.memory.embeddings import Embedder
from ai_agent.rag.chunks import Chunk
from ai_agent.redis_util import ensure_index, pack

MAX_RESULTS = 3
CANDIDATES = 10  # taken from each search before combining
RANK_CONSTANT = 60  # usual value for reciprocal rank fusion


class DocumentSearch(Protocol):
    def search(self, question: str) -> list[Chunk]: ...


class DocumentIndex:
    def __init__(
        self, redis: Redis, embedder: Embedder, namespace: str = "doc"
    ) -> None:
        self._redis = redis
        self._embedder = embedder
        self._prefix = f"{namespace}:"
        self._index = f"idx:{namespace}"

    def replace_all(self, chunks: list[Chunk]) -> None:
        # Embed first: if that fails, the current documents stay in place.
        vectors = [self._embedder.embed(f"{c.heading}\n{c.text}") for c in chunks]
        self._ensure_index()
        old_keys = list(self._redis.scan_iter(f"{self._prefix}*"))
        with self._redis.pipeline() as pipe:  # swap old for new in one step
            if old_keys:
                pipe.delete(*old_keys)
            for number, (chunk, vector) in enumerate(zip(chunks, vectors)):
                pipe.hset(
                    f"{self._prefix}{number}",
                    mapping={
                        "source": chunk.source,
                        "heading": chunk.heading,
                        "text": chunk.text,
                        "embedding": pack(vector),
                    },
                )
            pipe.execute()

    def search(self, question: str) -> list[Chunk]:
        """The best sections, most relevant first."""
        vector = self._embedder.embed(question)
        self._ensure_index()
        rankings = [self._by_meaning(vector), self._by_keywords(question)]

        # Reciprocal rank fusion: a section scores for being high in either
        # list, and more for being in both. Only ranks count, because the two
        # searches' own scores are not comparable.
        scores: dict[str, float] = {}
        found: dict[str, Chunk] = {}
        for docs in rankings:
            for rank, doc in enumerate(docs, start=1):
                scores[doc.id] = scores.get(doc.id, 0) + 1 / (RANK_CONSTANT + rank)
                found[doc.id] = Chunk(doc.source, doc.heading, doc.text)
        best = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [found[key] for key in best[:MAX_RESULTS]]

    def _by_meaning(self, vector: list[float]) -> list[Any]:
        query = (
            Query(f"*=>[KNN {CANDIDATES} @embedding $v AS distance]")
            .sort_by("distance")
            .paging(0, CANDIDATES)
            .return_fields("source", "heading", "text")
            .dialect(2)
        )
        return self._redis.ft(self._index).search(query, {"v": pack(vector)}).docs

    def _by_keywords(self, question: str) -> list[Any]:
        # Keeping only letters and digits also removes any query syntax.
        words = re.findall(r"[^\W_]+", question.lower())
        if not words:
            return []
        query = (
            Query("|".join(words))  # any word may match; Redis ranks with BM25
            .paging(0, CANDIDATES)
            .return_fields("source", "heading", "text")
            .dialect(2)
        )
        return self._redis.ft(self._index).search(query).docs

    def _ensure_index(self) -> None:
        fields = [TextField("heading", weight=2), TextField("text")]
        ensure_index(
            self._redis, self._index, self._prefix, self._embedder.dimensions, fields
        )
