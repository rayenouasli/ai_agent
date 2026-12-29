"""Redis helpers shared by episodic memory and document search."""

import struct

from redis import Redis, ResponseError
from redis.backoff import ExponentialBackoff
from redis.commands.search.field import Field, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.retry import Retry


def connect(url: str) -> Redis:
    return Redis.from_url(
        url,
        socket_connect_timeout=3,
        socket_timeout=3,
        retry=Retry(ExponentialBackoff(), 1),  # default is 10: a long wait
    )


def ensure_index(
    redis: Redis, name: str, prefix: str, dimensions: int, fields: list[Field]
) -> None:
    """Create a search index with an `embedding` field, unless it exists."""
    embedding = VectorField(
        "embedding",
        "FLAT",  # exact search; switch to HNSW for very large stores
        {"TYPE": "FLOAT32", "DIM": dimensions, "DISTANCE_METRIC": "COSINE"},
    )
    definition = IndexDefinition(prefix=[prefix], index_type=IndexType.HASH)
    try:
        redis.ft(name).create_index([*fields, embedding], definition=definition)
    except ResponseError as error:
        if "already exists" not in str(error).lower():
            raise


def pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)
