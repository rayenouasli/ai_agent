import argparse
import logging
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from redis import RedisError

from ai_agent.config import load_config
from ai_agent.controller.controller import handle_request
from ai_agent.harness.budget import BudgetExceededError
from ai_agent.harness.loop import StepLimitError
from ai_agent.harness.openai_llm import OpenAILLM
from ai_agent.memory.embeddings import OpenAIEmbedder
from ai_agent.memory.episodic import EpisodicMemory
from ai_agent.memory.session import Session
from ai_agent.rag.index import DocumentIndex
from ai_agent.redis_util import connect


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ai_agent")
    parser.add_argument("request", nargs="?", default="Where is order A42?")
    parser.add_argument("--session", help="remember this conversation (needs Redis)")
    parser.add_argument("--user", help="recall this user's past requests (needs Redis)")
    args = parser.parse_args()

    # Logs go to stderr, so stdout holds only the answer.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("ai_agent").setLevel(logging.INFO)

    load_dotenv(".env")
    try:
        config = load_config(os.environ)
        client = OpenAI(api_key=config.openai_api_key, timeout=30, max_retries=1)
        redis = connect(config.redis_url)
        embedder = OpenAIEmbedder(client)
        docs = DocumentIndex(redis, embedder)
        session = episodic = None
        if args.session is not None:
            session = Session(redis, args.session, args.user)
        if args.user is not None:
            episodic = EpisodicMemory(redis, embedder, args.user)
    except ValueError as error:
        sys.exit(str(error))

    llm = OpenAILLM(client, config.openai_model)
    try:
        answer = handle_request(
            llm, args.request, docs=docs, session=session, episodic=episodic
        )
        print(answer)
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {error}")
    except RedisError as error:
        sys.exit(f"Redis failed: {error}\nStart it with: docker compose up -d --wait")
    except (BudgetExceededError, StepLimitError) as error:
        sys.exit(f"Request stopped: {error}")


if __name__ == "__main__":
    main()
