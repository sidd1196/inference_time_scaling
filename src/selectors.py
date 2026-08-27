"""Selection strategies: how to turn N candidate answers into one answer.

The strategies form a hierarchy from cheap to expensive, and from baseline to
research frontier.

  majority_vote     DEPLOYABLE. Uses only the samples. This is the number you
                    are allowed to report as accuracy.

  weighted_vote     DEPLOYABLE. Weights answers by confidence signals (marker
                    presence, reasoning length). Implements ideas from
                    inverse-entropy weighting (IEW) research.

  universal_self_consistency
                    DEPLOYABLE but EXPENSIVE. Uses an LLM-as-judge call to pick
                    the most consistent answer from all candidates. Based on
                    Universal Self-Consistency (Chen et al., 2024).

  oracle_best_of_n  NOT DEPLOYABLE. Peeks at the answer key to pick the best
                    sample. It is a ceiling, and exists only to measure how much
                    signal the N samples contain.

The gap between majority_vote and oracle_best_of_n is *selection loss*: correct
answers that were present in the sample set but that majority vote failed to
pick out. The weighted and USC strategies attempt to close that gap.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .sampler import Model, Sample, used_marker


@dataclass
class Selection:
    answer: Optional[str]
    votes: int  # samples backing the chosen answer
    n_valid: int  # samples that produced a parseable answer
    deployable: bool
    strategy: str = "unknown"

    # Tokens the SELECTOR itself spent, on top of the N samples it was given.
    # Zero for every selector that only reads the samples; non-zero for USC,
    # which makes its own model call. The evaluator adds these into
    # cost_per_correct -- a selector that costs tokens must be charged for them,
    # or the whole cost/accuracy comparison is rigged in its favour.
    judge_output_tokens: int = 0
    judge_input_tokens: int = 0


def majority_vote(samples: Sequence[Sample]) -> Selection:
    """Self-consistency: pick the most common parsed answer.

    Deployable -- reads nothing but the samples themselves.

    Ties break toward the answer that appeared earliest in the sample list.
    Since sample order is just gather-completion order and carries no quality
    signal, this is an arbitrary-but-deterministic rule, not a smart one. It
    keeps runs reproducible without quietly inflating the score.
    """
    answers = [s.answer for s in samples if s.answer is not None]
    if not answers:
        return Selection(answer=None, votes=0, n_valid=0, deployable=True,
                         strategy="majority")

    counts = Counter(answers)
    best_count = max(counts.values())
    for answer in answers:  # first appearance wins the tie
        if counts[answer] == best_count:
            return Selection(
                answer=answer,
                votes=best_count,
                n_valid=len(answers),
                deployable=True,
                strategy="majority",
            )
    raise AssertionError("unreachable")


def weighted_vote(samples: Sequence[Sample]) -> Selection:
    """Confidence-weighted voting: weight each answer by quality signals.

    Deployable -- reads only the samples, no external calls.

    Implements a lightweight version of inverse-entropy weighting (IEW):
    answers from samples that used the requested #### marker format get a
    higher weight (the model followed instructions, suggesting more reliable
    reasoning), and longer reasoning chains get a small bonus (more step-by-step
    work correlates with correctness on math tasks).

    Whether this actually beats majority_vote is an empirical question this
    harness exists to answer -- do not assume it. Both bonuses are plausibly
    biased: on hard problems long reasoning often means the model is circling
    rather than working, and a missing marker may indicate a sample truncated by
    max_tokens (also more likely wrong) rather than weak instruction-following.
    Read the measured weighted_accuracy column before claiming an improvement.
    """
    answers = [s.answer for s in samples if s.answer is not None]
    if not answers:
        return Selection(answer=None, votes=0, n_valid=0, deployable=True,
                         strategy="weighted")

    # Build weighted scores per unique answer.
    scores: dict[str, float] = {}
    for sample in samples:
        if sample.answer is None:
            continue
        # Base weight: 1.0 per sample.
        weight = 1.0
        # Bonus for using the requested #### marker (instruction following).
        if used_marker(sample.text):
            weight += 0.5
        # Small bonus for longer reasoning (capped to avoid runaway).
        # Normalized: 200 tokens of reasoning ≈ +0.3 weight.
        reasoning_bonus = min(sample.output_tokens / 600.0, 0.5)
        weight += reasoning_bonus
        scores[sample.answer] = scores.get(sample.answer, 0.0) + weight

    best_answer = max(scores, key=scores.get)  # type: ignore[arg-type]
    # Count how many raw samples backed this answer (for reporting).
    raw_count = sum(1 for s in samples if s.answer == best_answer)
    return Selection(
        answer=best_answer,
        votes=raw_count,
        n_valid=len(answers),
        deployable=True,
        strategy="weighted",
    )


# ---------------------------------------------------------------------------
# Universal Self-Consistency (USC) — LLM-as-judge verifier
# ---------------------------------------------------------------------------

_USC_JUDGE_SYSTEM = (
    "You are an answer-selection judge. You are shown several candidate "
    "solutions to one problem and must report which final numeric answer is "
    "most likely correct. Do not solve the problem yourself and do not show "
    "reasoning. Reply with the number alone."
)

_USC_PROMPT_TEMPLATE = """\
You are a careful math judge. A student was asked the following question:

QUESTION:
{question}

The student generated {n} candidate answers. Here they are:

{candidates}

Your job: identify which final numeric answer is most likely correct, based on \
consistency across the candidates. Pick the answer that the majority of \
candidates agree on, considering the reasoning quality.

Reply with ONLY the final numeric answer (digits only, no units, no commas). \
Nothing else."""


async def universal_self_consistency(
    samples: Sequence[Sample],
    question: str,
    model: Model,
) -> Selection:
    """Universal Self-Consistency: use an LLM to pick the most consistent answer.

    DEPLOYABLE but EXPENSIVE — makes one additional LLM call per problem.

    Based on Chen et al. (2024) "Universal Self-Consistency". Instead of
    relying on exact string matching (which only works for numeric answers),
    USC sends all N candidate responses to a judge LLM that reads the reasoning
    and picks the most consistent answer. This works even when answers are
    semantically equivalent but formatted differently.

    For math tasks the improvement over majority_vote is modest (since answers
    are numeric), but the infrastructure generalizes to open-ended tasks where
    majority_vote cannot be applied at all.
    """
    from .sampler import Problem, parse_answer

    valid_samples = [s for s in samples if s.answer is not None]
    if not valid_samples:
        return Selection(answer=None, votes=0, n_valid=0, deployable=True,
                         strategy="usc")

    # Format candidates for the judge.
    candidate_lines = []
    for i, s in enumerate(valid_samples, 1):
        # Truncate very long reasoning to keep the judge prompt manageable.
        text = s.text[:800] if len(s.text) > 800 else s.text
        candidate_lines.append("--- Candidate {} ---\n{}".format(i, text))
    candidates_str = "\n\n".join(candidate_lines)

    prompt = _USC_PROMPT_TEMPLATE.format(
        question=question,
        n=len(valid_samples),
        candidates=candidates_str,
    )

    # Judge with the SAME backend but its own configuration. A shallow copy
    # shares the client and the semaphore (so judge calls stay inside the same
    # concurrency budget) while overriding two things that matter:
    #
    #   system      - the sweep's system prompt tells the model to solve a math
    #                 problem step by step and emit '#### <n>'. Applied to the
    #                 judge it directly contradicts "reply with the number
    #                 alone", and buys reasoning tokens the judge was told not
    #                 to produce.
    #   temperature - the sweep samples hot on purpose, for diversity. A
    #                 selector should not be stochastic; judge near-greedily.
    judge = copy.copy(model)
    judge.system = _USC_JUDGE_SYSTEM
    judge.temperature = 0.0

    judge_problem = Problem(id="usc_judge", question=prompt, answer="")
    judge_sample = await judge.generate(judge_problem, index=0)

    judge_out = judge_sample.output_tokens
    judge_in = judge_sample.input_tokens

    usc_answer = parse_answer(judge_sample.text) if judge_sample.text else None

    # If the judge's answer matches one of the candidates, use it.
    # Otherwise fall back to majority vote.
    candidate_answers = [s.answer for s in valid_samples]
    if usc_answer and usc_answer in candidate_answers:
        votes = candidate_answers.count(usc_answer)
        return Selection(
            answer=usc_answer,
            votes=votes,
            n_valid=len(candidate_answers),
            deployable=True,
            strategy="usc",
            judge_output_tokens=judge_out,
            judge_input_tokens=judge_in,
        )

    # Fallback: judge gave an answer not in the candidate set, or failed.
    # Use majority vote as the safe default. The judge call still happened, so
    # its tokens are still charged -- a failed selector is not a free one.
    fallback = majority_vote(samples)
    return Selection(
        answer=fallback.answer,
        votes=fallback.votes,
        n_valid=fallback.n_valid,
        deployable=True,
        strategy="usc_fallback",
        judge_output_tokens=judge_out,
        judge_input_tokens=judge_in,
    )


def oracle_best_of_n(samples: Sequence[Sample], gold: str) -> Selection:
    """CEILING ONLY -- NOT DEPLOYABLE. Reads the answer key.

    Returns the gold answer if any of the N samples produced it. Equivalent to
    pass@N: "did the model get it right at least once?"

    No deployed system can do this, because no deployed system has the answer
    key. Never report this as accuracy. It answers a narrower question: is the
    bottleneck the model's ability to generate a correct answer, or our ability
    to recognize one?
    """
    answers = [s.answer for s in samples if s.answer is not None]
    hit = gold in answers
    return Selection(
        answer=gold if hit else (answers[0] if answers else None),
        votes=answers.count(gold),
        n_valid=len(answers),
        deployable=False,
        strategy="oracle",
    )


def first_sample(samples: Sequence[Sample]) -> Selection:
    """Single-shot baseline: take sample 0 and ignore the rest. Deployable.

    Identical to majority_vote at N=1; kept separate so the baseline is named
    explicitly rather than inferred from the sweep.
    """
    if not samples:
        return Selection(answer=None, votes=0, n_valid=0, deployable=True,
                         strategy="first")
    answer = samples[0].answer
    return Selection(
        answer=answer,
        votes=1 if answer is not None else 0,
        n_valid=1 if answer is not None else 0,
        deployable=True,
        strategy="first",
    )


__all__: List[str] = [
    "Selection",
    "majority_vote",
    "weighted_vote",
    "universal_self_consistency",
    "oracle_best_of_n",
    "first_sample",
]
