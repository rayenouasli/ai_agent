import hashlib


def user_key(user_id: str) -> str:
    """A user ID made safe for Redis keys and queries.

    Hashing means special characters cannot alter a search filter, and an
    email address used as an ID is not visible in the key names.
    """
    if not user_id.strip():
        raise ValueError("Empty user ID")
    return hashlib.sha256(user_id.encode()).hexdigest()
