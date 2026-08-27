"""Sweep N over a dataset, tracking accuracy for each strategy plus token cost.

Sampling strategy for the sweep: each problem is sampled ONCE at max(ns), and
every N is scored on the prefix samples[:N]. This is deliberate.

  - It keeps the comparison paired. N=1 and N=16 are evaluated over the same
    draws, so the shape of the curve is the effect of N, not the variance of
    independent redraws.
  - It costs sum(ns)/max(ns) times less. For ns=[1,2,4,8,16] that is ~2x.

The cost accounting matches: the token cost reported at N is the cost of the
first N samples, which is exactly what a deployment at that N would pay.

Selectors compared:
  majority   — standard self-consistency (baseline)
  weighted   — confidence-weighted voting (IEW-inspired)
  usc        — Universal Self-Consistency via LLM-as-judge (expensive)
  oracle     — answer-key ceiling (not deployable)
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .sampler import Model, SampleSet, used_marker
from .selectors import (
    majority_vote,
    oracle_best_of_n,
    universal_self_consistency,
    weighted_vote,
)


@dataclass
class NResult:
    """Metrics at one value of N."""

    n: int

    # DEPLOYABLE. This is the accuracy number.
    majority_accuracy: float
    majority_stderr: float

    # DEPLOYABLE. Confidence-weighted voting.
    weighted_accuracy: float
    weighted_stderr: float

    # DEPLOYABLE but EXPENSIVE. LLM-as-judge.
    usc_accuracy: Optional[float] = None
    usc_stderr: Optional[float] = None

    # CEILING. Not achievable -- uses the answer key. Never report as accuracy.
    oracle_accuracy: float = 0.0
    oracle_stderr: float = 0.0

    # Selection loss for each deployable strategy (oracle - strategy).
    selection_loss: float = 0.0  # oracle - majority
    weighted_selection_loss: float = 0.0
    usc_selection_loss: Optional[float] = None

    output_tokens: int = 0
    input_tokens: int = 0
    output_tokens_per_problem: float = 0.0

    # The headline efficiency metric: output tokens spent per correct answer
    # under the deployable strategy. Rises once accuracy gains flatten.
    cost_per_correct: float = 0.0

    # USC pays for its own judge call on top of the N samples. Tracked and
    # charged separately -- comparing USC's accuracy against majority's cost
    # would make the expensive selector look free.
    usc_judge_output_tokens: Optional[int] = None
    usc_judge_input_tokens: Optional[int] = None
    usc_cost_per_correct: Optional[float] = None

    n_correct_majority: int = 0
    n_correct_weighted: int = 0
    n_correct_usc: Optional[int] = None
    n_correct_oracle: int = 0
    n_problems: int = 0

    # Sampling health, not model quality.
    unparseable_rate: float = 0.0
    marker_rate: float = 0.0
    error_rate: float = 0.0


@dataclass
class SweepResult:
    backend: str
    model: str
    n_problems: int
    ns: List[int]
    selectors: List[str] = field(default_factory=lambda: ["majority", "weighted", "oracle"])
    results: List[NResult] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "n_problems": self.n_problems,
            "ns": self.ns,
            "selectors": self.selectors,
            "results": [asdict(r) for r in self.results],
            "meta": self.meta,
        }


def _stderr(accuracy: float, n: int) -> float:
    """Binomial standard error of an accuracy estimate over n problems.

    Reported because a 200-problem eval carries roughly +/- 0.03 at p=0.8. Curve
    movements smaller than this are noise, and saying so up front is cheaper
    than being asked."""
    if n <= 0:
        return 0.0
    return math.sqrt(max(accuracy * (1.0 - accuracy), 0.0) / n)


def evaluate_sweep(
    sample_sets: Sequence[SampleSet],
    ns: Sequence[int],
    backend: str,
    model: str,
    meta: Dict[str, Any] = None,
) -> SweepResult:
    """Synchronous evaluation — runs majority, weighted, and oracle selectors."""
    n_problems = len(sample_sets)
    sweep = SweepResult(
        backend=backend,
        model=model,
        n_problems=n_problems,
        ns=list(ns),
        selectors=["majority", "weighted", "oracle"],
        meta=dict(meta or {}),
    )

    for n in ns:
        majority_hits = 0
        weighted_hits = 0
        oracle_hits = 0
        out_tokens = 0
        in_tokens = 0
        unparseable = 0
        with_marker = 0
        errored = 0
        total_samples = 0

        for sample_set in sample_sets:
            window = sample_set.samples[:n]
            gold = sample_set.problem.answer

            if majority_vote(window).answer == gold:
                majority_hits += 1
            if weighted_vote(window).answer == gold:
                weighted_hits += 1
            if oracle_best_of_n(window, gold).answer == gold:
                oracle_hits += 1

            for sample in window:
                total_samples += 1
                out_tokens += sample.output_tokens
                in_tokens += sample.input_tokens
                if sample.error:
                    errored += 1
                if sample.answer is None:
                    unparseable += 1
                if used_marker(sample.text):
                    with_marker += 1

        majority_accuracy = majority_hits / n_problems if n_problems else 0.0
        weighted_accuracy = weighted_hits / n_problems if n_problems else 0.0
        oracle_accuracy = oracle_hits / n_problems if n_problems else 0.0

        sweep.results.append(
            NResult(
                n=n,
                majority_accuracy=majority_accuracy,
                majority_stderr=_stderr(majority_accuracy, n_problems),
                weighted_accuracy=weighted_accuracy,
                weighted_stderr=_stderr(weighted_accuracy, n_problems),
                oracle_accuracy=oracle_accuracy,
                oracle_stderr=_stderr(oracle_accuracy, n_problems),
                selection_loss=oracle_accuracy - majority_accuracy,
                weighted_selection_loss=oracle_accuracy - weighted_accuracy,
                output_tokens=out_tokens,
                input_tokens=in_tokens,
                output_tokens_per_problem=(
                    out_tokens / n_problems if n_problems else 0.0
                ),
                cost_per_correct=(
                    out_tokens / majority_hits if majority_hits else float("inf")
                ),
                n_correct_majority=majority_hits,
                n_correct_weighted=weighted_hits,
                n_correct_oracle=oracle_hits,
                n_problems=n_problems,
                unparseable_rate=(
                    unparseable / total_samples if total_samples else 0.0
                ),
                marker_rate=with_marker / total_samples if total_samples else 0.0,
                error_rate=errored / total_samples if total_samples else 0.0,
            )
        )

    return sweep


async def evaluate_sweep_with_usc(
    sample_sets: Sequence[SampleSet],
    ns: Sequence[int],
    backend: str,
    model_name: str,
    model: Model,
    meta: Dict[str, Any] = None,
) -> SweepResult:
    """Async evaluation — runs all selectors including USC (requires model calls).

    USC makes one LLM call per problem per N to judge which candidate answer
    is most consistent. This is expensive but demonstrates the Universal
    Self-Consistency approach.
    """
    # First run the cheap selectors synchronously.
    sweep = evaluate_sweep(sample_sets, ns, backend, model_name, meta)
    sweep.selectors = ["majority", "weighted", "usc", "oracle"]

    # Now run USC for each N (async, all problems concurrent per N).
    for i, n in enumerate(ns):
        async def _usc_one(ss: SampleSet) -> Tuple[bool, int, int]:
            window = ss.samples[:n]
            sel = await universal_self_consistency(
                window, ss.problem.question, model
            )
            return (
                sel.answer == ss.problem.answer,
                sel.judge_output_tokens,
                sel.judge_input_tokens,
            )

        results = await asyncio.gather(*[_usc_one(ss) for ss in sample_sets])
        usc_hits = sum(1 for correct, _, _ in results if correct)
        judge_out = sum(out for _, out, _ in results)
        judge_in = sum(inp for _, _, inp in results)
        n_problems = len(sample_sets)
        usc_accuracy = usc_hits / n_problems if n_problems else 0.0

        row = sweep.results[i]
        row.usc_accuracy = usc_accuracy
        row.usc_stderr = _stderr(usc_accuracy, n_problems)
        row.n_correct_usc = usc_hits
        row.usc_judge_output_tokens = judge_out
        row.usc_judge_input_tokens = judge_in
        # USC pays for the N samples AND its judge call.
        row.usc_cost_per_correct = (
            (row.output_tokens + judge_out) / usc_hits
            if usc_hits
            else float("inf")
        )
        sweep.results[i].usc_selection_loss = (
            sweep.results[i].oracle_accuracy - usc_accuracy
        )

    return sweep


def format_table(sweep: SweepResult) -> str:
    """Console summary. Column headers carry the deployable/ceiling distinction
    so a screenshot of this table cannot be misread."""
    has_usc = any(r.usc_accuracy is not None for r in sweep.results)

    # Build header.
    cols = [
        "{:>4}".format("N"),
        "{:>16}".format("majority (real)"),
        "{:>16}".format("weighted"),
    ]
    if has_usc:
        cols.append("{:>16}".format("USC (judge)"))
    cols.extend([
        "{:>16}".format("oracle (ceiling)"),
        "{:>9}".format("sel.loss"),
        "{:>11}".format("out tok/prob"),
        "{:>13}".format("maj tok/corr"),
    ])
    if has_usc:
        cols.append("{:>13}".format("USC tok/corr"))
    cols.append("{:>7}".format("unparsed"))
    header = "  ".join(cols)
    lines = [header, "-" * len(header)]

    for r in sweep.results:
        parts = [
            "{:>4}".format(r.n),
            "{:>9.3f} +-{:.3f}".format(r.majority_accuracy, r.majority_stderr),
            "{:>9.3f} +-{:.3f}".format(r.weighted_accuracy, r.weighted_stderr),
        ]
        if has_usc:
            if r.usc_accuracy is not None:
                parts.append("{:>9.3f} +-{:.3f}".format(
                    r.usc_accuracy, r.usc_stderr or 0.0
                ))
            else:
                parts.append("{:>16}".format("—"))
        def _cost(value: Optional[float]) -> str:
            if value is None:
                return "{:>13}".format("—")
            if value == float("inf"):
                return "{:>13}".format("inf")
            return "{:>13,.0f}".format(value)

        parts.extend([
            "{:>9.3f} +-{:.3f}".format(r.oracle_accuracy, r.oracle_stderr),
            "{:>9.3f}".format(r.selection_loss),
            "{:>11,.0f}".format(r.output_tokens_per_problem),
            _cost(r.cost_per_correct),
        ])
        if has_usc:
            parts.append(_cost(r.usc_cost_per_correct))
        parts.append("{:>7.1%}".format(r.unparseable_rate))
        lines.append("  ".join(parts))

    lines.append("")
    lines.append(
        "  majority = self-consistency. weighted = confidence-calibrated voting."
    )
    if has_usc:
        lines.append(
            "  USC = Universal Self-Consistency (LLM-as-judge, 1 extra call/problem)."
        )
        lines.append(
            "  USC tok/corr INCLUDES the judge's own output tokens -- that is why"
        )
        lines.append("  it exceeds maj tok/corr at equal accuracy.")
    lines.append(
        "  oracle = uses the answer key, NOT deployable — it is a ceiling."
    )
    lines.append("  sel.loss = oracle - majority.")
    return "\n".join(lines)
