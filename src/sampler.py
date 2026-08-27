"""Async sampling: draw N candidate answers per problem, concurrently.

The core contract is `sample_n(model, problem, n)`, which fires all N calls in a
single `asyncio.gather`. Wall-clock for N=16 should track N=1, not 16x it.

Two backends share one interface:
  MockModel      - deterministic, no API, no cost. For pipeline testing only.
  AnthropicModel - real calls to the Claude API.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

DEFAULT_SYSTEM_PROMPT = (
    "You are solving a math problem. "
    "Reason step by step, then give the final numeric answer on its own last "
    "line in exactly this format:\n"
    "#### <number>\n"
    "The number must be plain digits with no units, no commas, no currency "
    "symbols, and no LaTeX. Give a decimal if the answer is not an integer."
)


@dataclass(frozen=True)
class Problem:
    """One dataset item. `answer` is ground truth, used only by scoring
    (and by MockModel, which is a simulator, not a model)."""

    id: str
    question: str
    answer: str


@dataclass
class Sample:
    """One candidate solution drawn from a model."""

    text: str
    answer: Optional[str]  # parsed final answer, None if unparseable
    output_tokens: int
    input_tokens: int = 0
    error: Optional[str] = None


@dataclass
class SampleSet:
    """All N samples for one problem, plus the wall-clock it took to draw them."""

    problem: Problem
    samples: List[Sample] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.samples)


# --------------------------------------------------------------------------
# Answer parsing
# --------------------------------------------------------------------------

_MARKER_RE = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")
_NUMBER_RE = re.compile(r"-?\$?[\d,]*\.?\d+")


def normalize_number(raw: str) -> Optional[str]:
    """Canonicalize a numeric string so '1,200', '$1200', '1200.0' all match."""
    cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if value == int(value):
        return str(int(value))
    return repr(round(value, 6))


def parse_answer(text: str) -> Optional[str]:
    """Extract the final answer from a completion.

    Primary path is the '#### <number>' marker the prompt asks for. Fallback is
    the last number in the text, which catches the common case where the model
    reasons correctly but drops the marker. If the fallback is doing heavy
    lifting, that is a prompt problem worth knowing about -- see
    `parse_marker_rate` in evaluator.py.
    """
    matches = _MARKER_RE.findall(text)
    if matches:
        return normalize_number(matches[-1])
    numbers = _NUMBER_RE.findall(text)
    for candidate in reversed(numbers):
        normalized = normalize_number(candidate)
        if normalized is not None:
            return normalized
    return None


def used_marker(text: str) -> bool:
    return bool(_MARKER_RE.search(text))


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------


class Model:
    """Interface both backends implement."""

    name = "model"

    async def generate(self, problem: Problem, index: int) -> Sample:
        raise NotImplementedError


class MockModel(Model):
    """Deterministic simulator. NOT a model -- it is handed the gold answer.

    Emits the correct answer with probability `p`, otherwise one of a small
    fixed pool of per-problem distractors. The distractor pool is deliberately
    small: real models make *correlated* errors, so wrong answers collide. If
    wrong answers were uniform random they would never collide and majority
    vote would look near-perfect, which would make the whole harness dishonest.

    Accuracy numbers from this backend describe the simulator's parameters, not
    any model's capability. It exists so the pipeline can be exercised at zero
    cost before spending on real calls.
    """

    name = "mock"

    def __init__(
        self,
        p: float = 0.65,
        seed: int = 0,
        n_distractors: int = 3,
        latency: float = 0.05,
    ) -> None:
        self.p = p
        self.seed = seed
        self.n_distractors = n_distractors
        self.latency = latency

    def _rand(self, *parts: object) -> float:
        """Stable uniform in [0, 1) from a hash of the parts -- no shared RNG
        state, so results do not depend on scheduling order."""
        key = ":".join(str(part) for part in (self.seed,) + parts).encode()
        digest = hashlib.sha256(key).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def _distractors(self, problem: Problem) -> List[str]:
        gold = normalize_number(problem.answer) or problem.answer
        try:
            base = float(gold)
        except ValueError:
            base = 42.0
        out: List[str] = []
        for k in range(self.n_distractors):
            offset = int(self._rand("distractor", problem.id, k) * 20) - 10
            if offset == 0:
                offset = k + 1
            value = base + offset
            candidate = normalize_number(str(value))
            if candidate is not None and candidate != gold:
                out.append(candidate)
        return out or [normalize_number(str(base + 1)) or "0"]

    async def generate(self, problem: Problem, index: int) -> Sample:
        if self.latency:
            # Jittered so the concurrency win is visible in wall-clock.
            await asyncio.sleep(self.latency * (0.5 + self._rand("lat", problem.id, index)))

        gold = normalize_number(problem.answer) or problem.answer
        if self._rand("correct", problem.id, index) < self.p:
            answer = gold
        else:
            pool = self._distractors(problem)
            pick = int(self._rand("pick", problem.id, index) * len(pool))
            answer = pool[min(pick, len(pool) - 1)]

        tokens = 80 + int(self._rand("tokens", problem.id, index) * 80)
        text = "Simulated reasoning for {}.\n#### {}".format(problem.id, answer)
        return Sample(text=text, answer=answer, output_tokens=tokens, input_tokens=40)


class AnthropicModel(Model):
    """Real Claude API calls via the async client.

    Reads ANTHROPIC_API_KEY from the environment (the SDK does this itself when
    the client is constructed with no api_key).
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_concurrency: int = 32,
        max_retries: int = 3,
    ) -> None:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'anthropic' package is required for --backend anthropic. "
                "Run: pip install -r requirements.txt"
            ) from exc

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment.")

        self.model = model
        self.max_tokens = max_tokens
        # Temperature > 0 is load-bearing here: Best-of-N and self-consistency
        # need diverse samples. At temperature 0 all N samples collapse to the
        # same answer and every strategy degenerates to single-shot.
        self.temperature = temperature
        self.system = system
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency
        self._client = AsyncAnthropic(max_retries=max_retries)
        self._sem_obj: Optional[asyncio.Semaphore] = None

    @property
    def _sem(self) -> asyncio.Semaphore:
        # Built on first use, inside the running loop. On Python 3.9 a Semaphore
        # constructed outside a loop binds to whatever get_event_loop() returns,
        # which is not the loop asyncio.run() creates.
        if self._sem_obj is None:
            self._sem_obj = asyncio.Semaphore(self.max_concurrency)
        return self._sem_obj

    async def generate(self, problem: Problem, index: int) -> Sample:
        async with self._sem:
            for attempt in range(self.max_retries):
                try:
                    response = await self._client.messages.create(
                        model=self.model,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        system=self.system,
                        messages=[{"role": "user", "content": problem.question}],
                    )
                    text = "".join(
                        block.text for block in response.content if block.type == "text"
                    )
                    return Sample(
                        text=text,
                        answer=parse_answer(text),
                        output_tokens=response.usage.output_tokens,
                        input_tokens=response.usage.input_tokens,
                    )
                except Exception as exc:  # noqa: BLE001 - surfaced, not swallowed
                    if attempt == self.max_retries - 1:
                        return Sample(
                            text="",
                            answer=None,
                            output_tokens=0,
                            input_tokens=0,
                            error="{}: {}".format(type(exc).__name__, exc),
                        )
                    await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")


class OpenAIModel(Model):
    """OpenAI API calls via the async client.

    Reads OPENAI_API_KEY from the environment.
    """

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_concurrency: int = 32,
        max_retries: int = 3,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'openai' package is required for --backend openai. "
                "Run: pip install openai"
            ) from exc

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set in the environment.")

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system = system
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency
        self._client = AsyncOpenAI(max_retries=max_retries)
        self._sem_obj: Optional[asyncio.Semaphore] = None

    @property
    def _sem(self) -> asyncio.Semaphore:
        if self._sem_obj is None:
            self._sem_obj = asyncio.Semaphore(self.max_concurrency)
        return self._sem_obj

    async def generate(self, problem: Problem, index: int) -> Sample:
        async with self._sem:
            for attempt in range(self.max_retries):
                try:
                    response = await self._client.chat.completions.create(
                        model=self.model,
                        max_completion_tokens=self.max_tokens,
                        temperature=self.temperature,
                        messages=[
                            {"role": "system", "content": self.system},
                            {"role": "user", "content": problem.question},
                        ],
                    )
                    choice = response.choices[0]
                    text = choice.message.content or ""
                    return Sample(
                        text=text,
                        answer=parse_answer(text),
                        output_tokens=response.usage.completion_tokens if response.usage else 0,
                        input_tokens=response.usage.prompt_tokens if response.usage else 0,
                    )
                except Exception as exc:  # noqa: BLE001
                    if attempt == self.max_retries - 1:
                        return Sample(
                            text="",
                            answer=None,
                            output_tokens=0,
                            input_tokens=0,
                            error="{}: {}".format(type(exc).__name__, exc),
                        )
                    await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")


class GeminiModel(Model):
    """Google Gemini API calls via the google-genai async client.

    Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
    """

    name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        max_tokens: int = 1024,
        temperature: float = 1.0,
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_concurrency: int = 32,
        max_retries: int = 3,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'google-genai' package is required for --backend gemini. "
                "Run: pip install google-genai"
            ) from exc

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in the environment."
            )

        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.system = system
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency
        self._client = genai.Client(api_key=api_key)
        self._sem_obj: Optional[asyncio.Semaphore] = None

    @property
    def _sem(self) -> asyncio.Semaphore:
        if self._sem_obj is None:
            self._sem_obj = asyncio.Semaphore(self.max_concurrency)
        return self._sem_obj

    async def generate(self, problem: Problem, index: int) -> Sample:
        from google.genai import types

        async with self._sem:
            for attempt in range(self.max_retries):
                try:
                    response = await self._client.aio.models.generate_content(
                        model=self.model,
                        contents=problem.question,
                        config=types.GenerateContentConfig(
                            system_instruction=self.system,
                            temperature=self.temperature,
                            max_output_tokens=self.max_tokens,
                        ),
                    )
                    text = response.text or ""
                    usage = response.usage_metadata

                    # candidates_token_count EXCLUDES thinking tokens, which
                    # 2.5-series models spend by default and which are billed as
                    # output. Counting only candidates makes Gemini look
                    # artificially cheap next to the other backends.
                    visible = getattr(usage, "candidates_token_count", 0) or 0
                    thinking = getattr(usage, "thoughts_token_count", 0) or 0

                    error = None
                    if not text:
                        # Usually the thinking budget consumed all of
                        # max_output_tokens, leaving nothing for the answer.
                        # Surface it as an error rather than letting it be
                        # silently miscounted as an unparseable answer.
                        finish = None
                        if getattr(response, "candidates", None):
                            finish = getattr(response.candidates[0], "finish_reason", None)
                        error = "empty response (finish_reason={}, thinking_tokens={})".format(
                            finish, thinking
                        )

                    return Sample(
                        text=text,
                        answer=parse_answer(text),
                        output_tokens=visible + thinking,
                        input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                        error=error,
                    )
                except Exception as exc:  # noqa: BLE001
                    if attempt == self.max_retries - 1:
                        return Sample(
                            text="",
                            answer=None,
                            output_tokens=0,
                            input_tokens=0,
                            error="{}: {}".format(type(exc).__name__, exc),
                        )
                    await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")


# --------------------------------------------------------------------------
# Concurrent sampling
# --------------------------------------------------------------------------


async def sample_n(model: Model, problem: Problem, n: int) -> SampleSet:
    """Draw N samples for one problem, all in flight at once."""
    start = time.perf_counter()
    samples = await asyncio.gather(*(model.generate(problem, i) for i in range(n)))
    return SampleSet(
        problem=problem, samples=list(samples), seconds=time.perf_counter() - start
    )


async def sample_dataset(
    model: Model, problems: Sequence[Problem], n: int
) -> List[SampleSet]:
    """Draw N samples for every problem. Problems are concurrent too -- the
    model's own semaphore is what bounds total in-flight requests."""
    return list(await asyncio.gather(*(sample_n(model, p, n) for p in problems)))
