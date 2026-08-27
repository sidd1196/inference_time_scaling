#!/usr/bin/env python3
"""Run an inference-time-scaling sweep.

    python run.py --backend mock --limit 20
    python run.py --backend anthropic --limit 10 --n 1 4
    python run.py --backend anthropic --limit 200 --n 1 2 4 8 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from typing import List

from src.config import DEFAULT_PATH as DEFAULT_CONFIG
from src.config import load_config, model_for
from src.evaluator import evaluate_sweep, evaluate_sweep_with_usc, format_table
from src.sampler import (
    AnthropicModel,
    GeminiModel,
    MockModel,
    OpenAIModel,
    Problem,
    sample_dataset,
)

DEFAULT_DATA = os.path.join("data", "gsm8k.jsonl")
DEFAULT_OUT = os.path.join("results", "run.json")


def load_jsonl(path: str, limit: int) -> List[Problem]:
    problems: List[Problem] = []
    with open(path) as handle:
        for i, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            problems.append(
                Problem(
                    id="q{}".format(i),
                    question=record["question"],
                    answer=str(record["answer"]).replace(",", "").strip(),
                )
            )
            if len(problems) >= limit:
                break
    return problems


def synthetic_problems(limit: int, seed: int = 0) -> List[Problem]:
    """Fallback problem set for the mock backend so the zero-cost pipeline check
    runs before GSM8K is downloaded. These are trivial and exist only to give
    the harness something shaped like a dataset."""
    rng = random.Random(seed)
    problems: List[Problem] = []
    for i in range(limit):
        a, b, c = rng.randint(3, 40), rng.randint(2, 12), rng.randint(1, 9)
        problems.append(
            Problem(
                id="syn{}".format(i),
                question=(
                    "A shop has {} boxes with {} items each, then sells {} items. "
                    "How many items remain?".format(a, b, c)
                ),
                answer=str(a * b - c),
            )
        )
    return problems


# Default models per backend — override with --model.
_DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5-20251001",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}

_BACKEND_CLS = {
    "anthropic": AnthropicModel,
    "openai": OpenAIModel,
    "gemini": GeminiModel,
}


def build_model(args: argparse.Namespace, config: dict):
    if args.backend == "mock":
        return MockModel(
            p=args.p,
            seed=args.seed,
            n_distractors=args.distractors,
            latency=args.mock_latency,
        )
    # --model wins, then config.json's models block, then the built-in default.
    model_name = (
        args.model or model_for(config, args.backend) or _DEFAULT_MODELS[args.backend]
    )
    cls = _BACKEND_CLS[args.backend]
    return cls(
        model=model_name,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        max_concurrency=args.concurrency,
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["mock", "anthropic", "openai", "gemini"],
        default="mock",
    )
    parser.add_argument("--limit", type=int, default=20, help="number of problems")
    parser.add_argument(
        "--n", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="values of N to sweep"
    )
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        help="JSON file holding API keys and per-backend default models. "
        "Optional -- environment variables work on their own. See "
        "config.example.json.",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="model name (defaults per backend: claude-haiku-4-5-20251001, "
        "gpt-4o-mini, gemini-2.5-flash)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="must be > 0; at 0 all N samples collapse and every strategy "
        "degenerates to single-shot",
    )
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument(
        "--usc",
        action="store_true",
        help="also evaluate Universal Self-Consistency. Costs one extra model "
        "call per problem per N -- with the default sweep that is 5x --limit "
        "additional calls on top of the samples.",
    )

    parser.add_argument("--p", type=float, default=0.65, help="mock: P(correct)")
    parser.add_argument("--seed", type=int, default=0, help="mock: RNG seed")
    parser.add_argument("--distractors", type=int, default=3, help="mock: error pool")
    parser.add_argument("--mock-latency", type=float, default=0.05)

    args = parser.parse_args()
    ns = sorted(set(args.n))
    n_max = max(ns)

    if args.backend != "mock" and args.temperature <= 0:
        parser.error(
            "--temperature must be > 0 for sampling-based strategies; "
            "at 0 all N samples are identical."
        )

    if args.usc and args.backend == "mock":
        parser.error(
            "--usc needs a real backend. The mock model is a simulator handed "
            "the answer key; asking it to judge candidate answers measures "
            "nothing."
        )

    # Keys from config.json into the environment, where the backends read them.
    # Silent for mock, which needs no credentials.
    config = load_config(args.config, verbose=args.backend != "mock")

    # Load problems.
    if os.path.exists(args.data):
        problems = load_jsonl(args.data, args.limit)
        source = args.data
    elif args.backend == "mock":
        problems = synthetic_problems(args.limit)
        source = "synthetic (mock only)"
        print(
            "note: {} not found -- using synthetic problems for the mock "
            "pipeline check.\n".format(args.data),
            file=sys.stderr,
        )
    else:
        parser.error(
            "{} not found. Build it first (see README/run sequence).".format(args.data)
        )

    if not problems:
        parser.error("no problems loaded from {}".format(source))

    model = build_model(args, config)

    print(
        "backend={}  model={}  problems={}  N sweep={}  (drawing {} samples/problem)".format(
            args.backend,
            getattr(model, "model", "mock-p{}".format(args.p)),
            len(problems),
            ns,
            n_max,
        )
    )

    started = time.perf_counter()
    sample_sets = await sample_dataset(model, problems, n_max)
    wall = time.perf_counter() - started

    total_calls = len(problems) * n_max
    per_problem = [s.seconds for s in sample_sets]
    print(
        "\ndrew {} samples in {:.1f}s wall  ({:.1f} calls/s; "
        "median per-problem gather {:.2f}s)".format(
            total_calls,
            wall,
            total_calls / wall if wall else 0.0,
            sorted(per_problem)[len(per_problem) // 2] if per_problem else 0.0,
        )
    )

    failures = sum(1 for s in sample_sets for x in s.samples if x.error)
    if failures:
        first = next(x.error for s in sample_sets for x in s.samples if x.error)
        print(
            "WARNING: {}/{} calls failed after retries. First error: {}".format(
                failures, total_calls, first
            ),
            file=sys.stderr,
        )

    meta = {
        "wall_seconds": round(wall, 3),
        "samples_drawn": total_calls,
        "n_max_drawn": n_max,
        "data_source": source,
        "temperature": args.temperature if args.backend != "mock" else None,
        "max_tokens": args.max_tokens if args.backend != "mock" else None,
        "usc_enabled": args.usc,
        "mock_p": args.p if args.backend == "mock" else None,
        "mock_seed": args.seed if args.backend == "mock" else None,
        "median_gather_seconds": round(
            sorted(per_problem)[len(per_problem) // 2] if per_problem else 0.0, 3
        ),
        "note": (
            "MOCK BACKEND: a simulator handed the answer key. Accuracy here "
            "describes the simulator's parameters, not any model."
            if args.backend == "mock"
            else "oracle_accuracy uses the answer key and is a CEILING, not a "
            "deployable result."
        ),
    }

    model_name = getattr(model, "model", "mock")
    if args.usc:
        judge_calls = len(problems) * len(ns)
        print("\nrunning USC judge: {} extra model calls...".format(judge_calls))
        sweep = await evaluate_sweep_with_usc(
            sample_sets,
            ns,
            backend=args.backend,
            model_name=model_name,
            model=model,
            meta=meta,
        )
    else:
        sweep = evaluate_sweep(
            sample_sets,
            ns,
            backend=args.backend,
            model=model_name,
            meta=meta,
        )

    print("\n" + format_table(sweep))

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(sweep.to_dict(), handle, indent=2)
    print("\nwrote {}".format(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
