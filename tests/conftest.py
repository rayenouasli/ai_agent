import uuid

import pytest
from redis import ConnectionError as RedisConnectionError
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry


@pytest.fixture
def redis_namespace():
    """A real Redis and a namespace of its own, deleted after the test.

    Vector search needs the real one: docker compose up -d --wait
    """
    redis = Redis(socket_connect_timeout=1, retry=Retry(NoBackoff(), 0))
    try:
        redis.ping()
    except RedisConnectionError:
        pytest.skip("Redis is not running")
    namespace = f"test-{uuid.uuid4()}"
    yield redis, namespace
    for key in redis.scan_iter(f"{namespace}:*"):
        redis.delete(key)
    if f"idx:{namespace}".encode() in redis.execute_command("FT._LIST"):
        redis.ft(f"idx:{namespace}").dropindex()
