import sys

from ai_agent.controller.controller import handle_request
from ai_agent.harness.llm import FakeLLM


def main() -> None:
    request = " ".join(sys.argv[1:]) or "Where is order A42?"
    print(handle_request(FakeLLM(), request))


if __name__ == "__main__":
    main()
