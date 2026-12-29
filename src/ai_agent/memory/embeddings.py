"""Embeddings: turn a text into numbers that represent its meaning."""

from typing import Protocol

from openai import OpenAI

# Vectors from different models cannot be compared. If you change the model,
# clear the stored episodes too.
MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


class Embedder(Protocol):
    dimensions: int

    def embed(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    dimensions = DIMENSIONS

    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def embed(self, text: str) -> list[float]:
        response = self._client.embeddings.create(model=MODEL, input=text)
        return response.data[0].embedding
