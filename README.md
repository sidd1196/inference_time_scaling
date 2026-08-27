# Inference-time scaling harness

Measures when **Best-of-N** and **self-consistency** actually beat single-shot
sampling from a frozen LLM, and what they cost.

Sampling more and voting is the cheapest way to buy accuracy without touching
weights — but it is bounded, and the bound arrives sooner than the headline
numbers suggest. This harness measures three things at once:

1. **What you can deploy** — accuracy under majority vote, which reads only the samples.
2. **What the samples contain** — accuracy under an oracle that peeks at the answer key. A ceiling, never a result.
3. **What it costs** — output tokens per correct answer, which is where diminishing returns show up first.

The distance between (1) and (2) is **selection loss**: problems the model
already solved somewhere in its N samples, that voting failed to pick out. That
gap is the actual target for a better selector — a verifier, a reward model,
weighted voting. Reporting (2) as accuracy is the standard way these results get
oversold.

---

## How it works

```mermaid
flowchart TB
    A["build_data.py math"] --> B[("data/math.jsonl<br/>200 problems, numeric answers")]
    B --> C["run.py --backend openai --n 1 2 4 8 16"]
    C --> D["sample_n()<br/>16 draws per problem at temperature 1.0<br/>every problem and every draw concurrent"]
    D --> E["parse_answer()<br/>answer marker, else last number in the text"]
    E --> F["score each N on the first N of those draws<br/>one draw set, five points on the curve"]

    F --> S1["majority_vote<br/>DEPLOYABLE"]
    F --> S2["weighted_vote<br/>DEPLOYABLE"]
    F --> S3["universal_self_consistency<br/>DEPLOYABLE<br/>one judge call per problem"]
    F --> S4["oracle_best_of_n<br/>CEILING, not deployable<br/>reads the answer key"]

    S1 --> R[("results/run.json")]
    S2 --> R
    S3 --> R
    S4 --> R
    R --> P["plot.py<br/>accuracy_vs_n.png<br/>cost_per_correct_vs_n.png"]

    style S4 stroke-dasharray: 5 5
```

Two things in that diagram are easy to miss and account for most of what the
harness is doing.

**Each problem is sampled once, at max(N).** Every N in the sweep is then scored
on the prefix `samples[:N]` — so the whole curve comes from one set of draws.
N=1 and N=16 see the same samples, which makes the comparison paired and roughly
halves the API bill.

**All four selectors read that same set.** They differ only in how they pick a
winner from it, which is what makes them comparable at all. Three are deployable;
`oracle_best_of_n` is not, because it reads the answer key — it exists to measure
what the samples already contain. The gap between it and `majority_vote` is the
selection loss above.

---

## Run it in Colab

`notebooks/inference_time_scaling.ipynb` walks the whole sequence — free
pipeline check, dataset build, smoke test, full sweep, inline charts. A CPU
runtime is correct; the workload is API-bound and a GPU buys nothing.

Two Colab-specific things the notebook handles: the API key comes from Colab
Secrets rather than a cell (a key pasted into a notebook ships with the
notebook), and `results/` is downloaded before the runtime disconnects.

## Or locally

```bash
python3 -m venv inf_t_s_env && source inf_t_s_env/bin/activate
pip install -r requirements.txt
```

## Run

**Pipeline check — no API calls, no cost.** Falls back to a synthetic problem
set if `data/gsm8k.jsonl` doesn't exist yet, so this works before you download
anything:

```bash
python run.py --backend mock --limit 20
```

**Build the dataset.** `data/*.jsonl` is gitignored, so this is how a fresh
clone gets its problems. Two sets are available:

```bash
python build_data.py gsm8k              # 200 GSM8K test problems -> data/gsm8k.jsonl
python build_data.py math               # 200 MATH-500 problems   -> data/math.jsonl
```

`math` takes levels 3–5 and **keeps only problems whose gold answer is already a
plain number.** MATH answers are frequently LaTeX — `\frac{3}{4}`, `2\sqrt{3}`,
`(-\infty, 5)` — and this harness scores numerically, so those would be marked
wrong even when the model is right. The filter avoids a LaTeX equivalence layer
at the cost of narrowing the benchmark; it is a real limitation, restated below.

**Real run.** Keys come from the environment or from `config.json` (gitignored;
see `config.example.json`):

```bash
export OPENAI_API_KEY=sk-...
python run.py --backend openai --data data/math.jsonl --limit 10 --n 1 4   # smoke test
python run.py --backend openai --data data/math.jsonl --limit 200 --n 1 2 4 8 16 --usc
python plot.py results/run.json
```

The reported run used exactly that second command with `--concurrency 32`:
3,200 samples, 13.5 minutes.

Outputs `results/run.json`, `results/accuracy_vs_n.png`,
`results/cost_per_correct_vs_n.png`.

### Options

| Flag | Default | |
|---|---|---|
| `--backend` | `mock` | `mock` (free, deterministic), `openai`, `anthropic`, `gemini` |
| `--data` | `data/gsm8k.jsonl` | problem set to run |
| `--limit` | `20` | problems to evaluate |
| `--n` | `1 2 4 8 16` | values of N to sweep |
| `--usc` | off | also evaluate Universal Self-Consistency. One extra judge call per problem *per N* — with the default sweep that is 5× `--limit` calls on top of the samples |
| `--model` | per backend | `gpt-4o-mini`, `claude-haiku-4-5-20251001`, `gemini-2.5-flash` |
| `--temperature` | `1.0` | must be > 0 — see below |
| `--max-tokens` | `1024` | |
| `--concurrency` | `32` | ceiling on in-flight API requests |
| `--config` | `config.json` | JSON file of API keys and per-backend default models; optional, env vars work alone |
| `--out` | `results/run.json` | |
| `--p` / `--seed` / `--distractors` | `0.65` / `0` / `3` | mock backend only |

---

## Layout

```
src/sampler.py      Problem/Sample types, answer parsing, sample_n(),
                    MockModel + OpenAIModel + AnthropicModel + GeminiModel
src/selectors.py    majority_vote, weighted_vote, universal_self_consistency
                    (all deployable) | oracle_best_of_n (ceiling)
src/evaluator.py    sweep N, track accuracy per strategy + token cost
src/config.py       key/model loading from config.json
build_data.py       dataset builder (gsm8k | math)
run.py              CLI
plot.py             both charts
notebooks/          Colab notebook
```

**Note on notebooks and `asyncio`.** `run.py` calls `asyncio.run()`, which fails
inside a Jupyter/Colab cell — there is already a running event loop. Invoking it
as `!python run.py` works, because that is a subprocess. To call the library
directly from a cell, use top-level `await sample_n(...)`; the notebook's
appendix demonstrates both.

---

## Design notes

**N samples fire concurrently.** `sample_n` puts all N calls into a single
`asyncio.gather`, and problems are gathered too — the sweep is one flat
concurrent workload, not a loop. A semaphore on each real backend bounds total
in-flight requests so a 200×16 sweep doesn't open 3200 sockets; it does not
serialize the N samples of one problem. Measured on the mock backend at 50ms
simulated latency: N=1 → 0.058s, N=16 → 0.075s. Wall-clock is recorded in
`run.json` so the claim stays checkable on real runs.

**Each problem is sampled once at max(N); every N is scored on the prefix
`samples[:N]`.** This keeps the comparison paired — N=1 and N=16 are evaluated
over the same draws, so the curve's shape is the effect of N rather than
variance between independent redraws. It also costs about half as much on
`--n 1 2 4 8 16`. Token cost reported at N is the cost of the first N samples,
which is what a deployment at that N would actually pay.

**Temperature must be > 0.** At temperature 0 all N samples collapse to the same
answer and every strategy degenerates to single-shot. `run.py` rejects it rather
than emitting a flat, meaningless curve.

**Answer parsing** looks for the `#### <number>` marker the prompt requests, and
falls back to the last number in the response. The fallback rescues real
completions that reason correctly but drop the marker — but it can also mask a
broken prompt, so `marker_rate` is reported per sweep. Low accuracy with low
`marker_rate` is a formatting problem, not a capability one.

**The mock backend is a simulator, not a model.** It is handed the answer key and
returns it with probability `p`. Its accuracy numbers describe its own
parameters and nothing else; it exists so the whole pipeline can be exercised at
zero cost. Its wrong answers are drawn from a small fixed per-problem distractor
pool rather than uniform noise — uniform-random errors never collide, which
would make majority vote look near-perfect and the measurement worthless. Real
models make correlated errors.

**Error bars are binomial standard error** (`sqrt(p(1-p)/n)`), ≈ ±0.03 at 200
problems. Movements in the curve smaller than that are noise.

---

## Reading the output

```
   N  majority (real)  weighted  USC (judge)  oracle (ceiling)  sel.loss  out tok/prob  maj tok/corr  USC tok/corr  unparsed
```

The USC columns appear only with `--usc`.

| Column | |
|---|---|
| `majority (real)` | **Deployable.** Self-consistency. This is the accuracy number. |
| `weighted` | **Deployable.** Voting weighted by marker use and reasoning length. |
| `USC (judge)` | **Deployable.** An LLM judge picks among the candidates. Falls back to majority when the judge fails — see Finding 4 for why that matters. |
| `oracle (ceiling)` | **Not deployable.** Reads the answer key; equivalent to pass@N. Upper bound on what a perfect selector could reach. |
| `sel.loss` | `oracle − majority`. Correct answers present in the samples but not selected. |
| `out tok/prob` | Mean output tokens spent per problem at this N. |
| `maj tok/corr` | Output tokens per correct answer under majority vote — the diminishing-returns metric. |
| `USC tok/corr` | Same, for USC, and it **includes the judge's own output tokens**. A selector that spends tokens to choose is charged for them. |
| `unparsed` | Share of samples with no extractable answer. Sampling health, not model quality. |

`run.json` additionally carries per-N input tokens, judge tokens, `marker_rate`,
`error_rate`, raw correct counts, and run metadata (wall-clock, temperature,
sample count). Note that `error_rate` covers the **sampling** path only; judge
failures are not counted there, which is how Finding 4 went unnoticed during the
run.

---

## Finding

**Setup.** 200 problems from MATH-500, levels 3–5, filtered to those whose gold
answer is already a plain number (see Limitations). `gpt-4o-mini`, temperature
1.0, `--n 1 2 4 8 16`, USC enabled. 3,200 samples in 13.5 minutes wall-clock.
Sampling was clean: 0% unparseable at every N, marker rate steady at 0.83–0.85,
zero API errors on the sampling path.

| N | majority | weighted | USC † | oracle (ceiling) | sel. loss | tok/correct |
|---|---|---|---|---|---|---|
| 1 | 71.5% | 71.5% | 71.5% | 71.5% | 0.0 | 838 |
| 2 | 71.5% | 72.5% | 73.5% | 77.5% | 6.0 | 1,683 |
| 4 | 77.0% | 78.0% | 77.0% | 84.0% | 7.0 | 3,138 |
| 8 | 78.0% | 77.5% | 77.0% | 88.0% | 10.0 | 6,268 |
| 16 | **79.0%** | 79.0% | 77.5% | **91.5%** | **12.5** | 12,394 |

Binomial standard error is ±2.9 to ±3.2 points throughout; movements smaller
than that are not resolved by 200 problems. † The USC column is not a valid
measurement at N ≥ 4 — see finding 4.

![accuracy vs N](results/accuracy_vs_n.png)

![output tokens per correct answer vs N](results/cost_per_correct_vs_n.png)

The grey band in the first chart is selection loss. Its widening is the point of
the whole exercise. The USC series in both charts is drawn from the numbers in
the table above and inherits their defect — read it as inconclusive at N ≥ 4.

**1. Voting buys 7.5 points, and three-quarters of it has arrived by N=4.**
71.5% → 79.0% costs 14.8× the output tokens. 5.5 of those 7.5 points are already
there at N=4, for 3.7×. The last leg, N=4 → N=16, moves accuracy 2.0 points for
4× the spend — less than one standard error, so this run cannot demonstrate that
it moved at all. On this task the defensible operating point is **N=4**.

**2. Selection loss widens with N. This is the result.** The ceiling climbs 20
points (71.5% → 91.5%) and is still climbing at N=16. Deployable accuracy climbs
7.5 and flattens. The gap between them goes 0 → 6.0 → 7.0 → 10.0 → 12.5 points.

Concretely, at N=16 a correct answer is present somewhere in the sample set for
**183 of 200 problems, and majority vote returns it for 158**. The 25-problem
difference is not a capability failure — the model already solved those
problems. It is a *selection* failure: a correct answer appearing once in 16
loses to a wrong answer appearing twice. Past N≈4, extra samples mostly buy
ceiling rather than accuracy. The 12.5 points sitting in that gap are the
largest single prize in this setup, and no amount of additional sampling
collects them — a better selector does.

**3. Confidence weighting bought nothing.** `weighted_vote` weights answers by
marker use and reasoning length. It moves accuracy by at most 1.0 point at any
N, and lands exactly on majority at N=1 and N=16. Both signals are inside the
noise floor. The hypothesis its docstring flags as untested — that instruction
following and longer chains correlate with correctness — is **not supported
here**, and the flat result is reported rather than dropped.

**4. The USC measurement failed silently, and the harness scored the failure as
a result.** Judge output tokens summed over 200 judge calls were 233, 199, 38,
41, 32 at N = 1, 2, 4, 8, 16. The judge is instructed to reply with digits
alone, so a call that succeeds returns ≈1 output token; one that fails returns
empty text and 0 tokens, and `universal_self_consistency` then falls back to
majority vote. That arithmetic puts roughly **30–40 of 200 judge calls
succeeding at N ≥ 4**. Judge *input* tokens agree: each extra candidate adds
~167 input tokens (measured N=1 → N=2), so N=16 should have cost ~3,000 input
tokens per problem and recorded 688.

So the USC row at N ≥ 4 is largely majority vote wearing a different label, and
"USC underperforms majority" is **not** a conclusion this run supports. The
likely cause is a tokens-per-minute limit: 200 judge calls fire concurrently,
each carrying every candidate's full reasoning, and `OpenAIModel.generate` gives
up after 3 retries with 1s/2s backoff. Two harness defects made it invisible —
`error_rate` counts sampling failures only, so judge failures never reached the
output, and the fallback path is indistinguishable there from a judge that
actually answered. Both need fixing before any USC number here is quoted. At
N=2, the one setting where the judge mostly ran, USC scored 73.5% against
majority's 71.5% — two points, inside the error bar.

**What this buys you.** Self-consistency is real, trivial to implement, and
worth about 7 points for 4× the tokens on this task. It is not a curve you can
keep riding: the deployable line is flat by N=8 while the ceiling is still
rising. Everything interesting left in this setup lives in the gap between them.

---

## Limitations

- **The benchmark is filtered.** Results are over 200 MATH-500 problems at
  levels 3–5 whose gold answer is a plain number. Problems answering with LaTeX
  — fractions, radicals, intervals, symbolic expressions — were dropped, because
  the scorer compares numerically. Accuracy here describes numeric-answer
  competition problems, not MATH as a whole, and is not comparable to published
  MATH numbers.
- Single dataset, single model (`gpt-4o-mini`), single temperature. Nothing here
  establishes how the curves move across task difficulty or model scale.
- **USC is unmeasured at N ≥ 4** in this run: most judge calls failed and fell
  back to majority vote without saying so. See Finding 4.
- Majority vote requires answers that compare exactly. It applies to numeric and
  short-form tasks; it does not transfer to open-ended generation without a
  different notion of agreement.
- `cost_per_correct` counts output tokens only. Input tokens are recorded in
  `run.json` but excluded from the headline metric, since the prompt is
  re-sent per sample and would otherwise swamp the comparison at large N.
- 200 problems gives ±0.03 accuracy resolution. Distinguishing closely-spaced
  points on the curve needs more.
