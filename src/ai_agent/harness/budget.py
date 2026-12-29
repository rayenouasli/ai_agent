"""One budget per request, shared by the supervisor and all its subagents."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from ai_agent.harness.llm import LLM, Message, Reply, Usage
from ai_agent.harness.tool import Tool


@dataclass(frozen=True)
class Limits:
    max_calls: int = 15
    max_tokens: int = 30_000  # input + output
    max_seconds: float = 60


class BudgetExceededError(RuntimeError):
    """Ends the whole request. The loop never hands this one to the LLM."""


class BudgetedLLM:
    """Wraps an LLM and refuses new calls once a limit is reached.

    Limits are checked before each call, so the call already running can go
    a little over. Its answer has been paid for, so it is still used.
    """

    def __init__(
        self, llm: LLM, limits: Limits, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._llm = llm
        self._limits = limits
        self._clock = clock
        self._start = clock()
        self.calls = 0
        self.usage = Usage()

    @property
    def tokens(self) -> int:
        return self.usage.input_tokens + self.usage.output_tokens

    @property
    def seconds(self) -> float:
        return self._clock() - self._start

    def complete(
        self, messages: list[Message], tools: list[Tool], instructions: str = ""
    ) -> Reply:
        self._check()
        self.calls += 1  # counted first, so failed calls count too
        reply = self._llm.complete(messages, tools, instructions)
        self.usage += reply.usage
        return reply

    def _check(self) -> None:
        limits = self._limits
        if self.calls >= limits.max_calls:
            raise BudgetExceededError(f"LLM call limit reached ({limits.max_calls})")
        if self.tokens >= limits.max_tokens:
            raise BudgetExceededError(f"Token limit reached ({limits.max_tokens})")
        if self.seconds >= limits.max_seconds:
            raise BudgetExceededError(f"Time limit reached ({limits.max_seconds}s)")
