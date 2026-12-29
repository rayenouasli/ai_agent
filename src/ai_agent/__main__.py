import logging
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from ai_agent.config import load_config
from ai_agent.controller.controller import handle_request
from ai_agent.harness.budget import BudgetExceededError
from ai_agent.harness.loop import StepLimitError
from ai_agent.harness.openai_llm import OpenAILLM


def main() -> None:
    # Logs go to stderr, so stdout holds only the answer.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("ai_agent").setLevel(logging.INFO)

    load_dotenv(".env")
    try:
        config = load_config(os.environ)
    except ValueError as error:
        sys.exit(str(error))

    client = OpenAI(api_key=config.openai_api_key, timeout=30, max_retries=1)
    request = " ".join(sys.argv[1:]) or "Where is order A42?"
    try:
        print(handle_request(OpenAILLM(client, config.openai_model), request))
    except OpenAIError as error:
        sys.exit(f"OpenAI request failed: {error}")
    except (BudgetExceededError, StepLimitError) as error:
        sys.exit(f"Request stopped: {error}")


if __name__ == "__main__":
    main()
