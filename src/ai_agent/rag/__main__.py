"""Index the documents: python -m ai_agent.rag"""

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from redis import RedisError

from ai_agent.config import load_config
from ai_agent.memory.embeddings import OpenAIEmbedder
from ai_agent.rag.chunks import load_chunks
from ai_agent.rag.index import DocumentIndex
from ai_agent.redis_util import connect


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ai_agent.rag")
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    folder = parser.parse_args().docs

    chunks = load_chunks(folder)
    if not chunks:  # never replace a working index with nothing
        sys.exit(f"No Markdown sections found in {folder}/")

    load_dotenv(".env")
    try:
        config = load_config(os.environ)
    except ValueError as error:
        sys.exit(str(error))
    client = OpenAI(api_key=config.openai_api_key, timeout=30, max_retries=1)
    index = DocumentIndex(connect(config.redis_url), OpenAIEmbedder(client))
    try:
        index.replace_all(chunks)
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {error}")
    except RedisError as error:
        sys.exit(f"Redis failed: {error}\nStart it with: docker compose up -d --wait")
    print(f"Indexed {len(chunks)} sections from {folder}/")


if __name__ == "__main__":
    main()
