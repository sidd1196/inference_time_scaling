#!/usr/bin/env python3
"""Plot a sweep: accuracy vs N (with the selection-loss gap shaded), and
cost-per-correct vs N.

    python plot.py results/run.json

Every selector the sweep actually evaluated is drawn. Selectors that were not
run (USC without `--usc`) are absent from the JSON as nulls and are skipped
rather than drawn as gaps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Palette: validated categorical slots, plus chart chrome. Light surface #fcfcfb.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Colour follows the selector, identically in both charts.
#
# Slots 1/2/3 are the documented categorical order. The fourth series takes
# violet (slot 7) rather than slot 4 (yellow): with four lines overlapping, any
# two can end up neighbours, so the all-pairs gate applies -- and yellow against
# the oracle's orange scores normal-vision dE 13.7, below the floor of 15. The
# palette's own note sanctions re-picking that slot when four or more series put
# yellow and orange on screen together. Violet passes all-pairs at 16.3.
DEPLOYABLE = "#2a78d6"  # majority vote      (slot 1, blue)
CEILING = "#eb6834"  # oracle                (slot 2, orange)
WEIGHTED = "#1baf7a"  # weighted vote        (slot 3, aqua)
USC = "#4a3aa7"  # universal self-consistency (slot 7, violet)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": AXIS,
    }
)


def style_axes(ax) -> None:
    """Recessive chrome: hairline solid horizontal grid, no top/right spines."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.xaxis.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(length=0, labelsize=10)


def log2_axis(ax, ns: List[int]) -> None:
    """N doubles, so space it that way -- on a linear axis the interesting
    low-N region is squashed into the left edge."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(min(ns) * 0.85, max(ns) * 1.18)


def column(rows: List[Dict[str, Any]], key: str) -> Optional[List[float]]:
    """Return `key` across the sweep, or None if the selector was not run.

    A selector is either evaluated at every N or at none of them, so a single
    null means the whole series is absent. A partially-null column would mean
    the evaluator changed shape mid-sweep -- treat it as absent rather than
    plotting a broken line.
    """
    values = [row.get(key) for row in rows]
    if any(value is None for value in values):
        return None
    return [float(value) for value in values]


def label_endpoints(ax, x: float, entries: List[Tuple[float, str]], fmt: str) -> None:
    """Annotate the last point of each series, nudged apart when they collide.

    With four selectors converging at high N the endpoint labels can overlap.
    Positions are resolved in display space -- the y axis is linear but the
    figure height is not known until now -- and pushed to a minimum gap.
    """
    if not entries:
        return

    ordered = sorted(entries, key=lambda item: item[0])
    positions = [ax.transData.transform((x, value))[1] for value, _ in ordered]

    min_gap = 13.0  # points; ~1.2x the 10pt label height
    for i in range(1, len(positions)):
        if positions[i] - positions[i - 1] < min_gap:
            positions[i] = positions[i - 1] + min_gap

    # Re-centre the nudged stack so it does not drift upward off the axes.
    original_mid = (
        ax.transData.transform((x, ordered[0][0]))[1]
        + ax.transData.transform((x, ordered[-1][0]))[1]
    ) / 2
    shift = original_mid - (positions[0] + positions[-1]) / 2
    positions = [p + shift for p in positions]

    for (value, color), target in zip(ordered, positions):
        anchor = ax.transData.transform((x, value))[1]
        ax.annotate(
            fmt.format(value),
            (x, value),
            textcoords="offset points",
            xytext=(9, target - anchor),
            va="center",
            fontsize=10,
            color=INK_2,
        )


def plot_accuracy(rows: List[Dict[str, Any]], meta: Dict[str, Any], path: str) -> None:
    ns = [r["n"] for r in rows]
    majority = column(rows, "majority_accuracy")
    oracle = column(rows, "oracle_accuracy")
    maj_err = column(rows, "majority_stderr")
    ora_err = column(rows, "oracle_stderr")
    weighted = column(rows, "weighted_accuracy")
    wei_err = column(rows, "weighted_stderr")
    usc = column(rows, "usc_accuracy")
    usc_err = column(rows, "usc_stderr")

    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=200)
    style_axes(ax)

    # The gap IS the finding, so it gets its own fill -- neutral, so it does not
    # compete with any series for identity. It spans majority to oracle: the
    # loss of the selector you would actually deploy.
    ax.fill_between(ns, majority, oracle, color=MUTED, alpha=0.13, linewidth=0)

    # Ceiling first so the deployable selectors draw over it.
    series: List[Tuple[List[float], List[float], str, str, str]] = [
        (oracle, ora_err, CEILING, "Oracle best-of-N (ceiling, not deployable)", "-"),
        (majority, maj_err, DEPLOYABLE, "Majority vote (deployable)", "-"),
    ]
    # Weighted is dashed: at N=1 it is majority by definition (one sample, one
    # vote), so a solid line would sit exactly on top and hide it.
    if weighted is not None:
        series.append(
            (weighted, wei_err, WEIGHTED, "Weighted vote (deployable)", (0, (5, 2)))
        )
    if usc is not None:
        series.append(
            (usc, usc_err, USC, "Universal self-consistency (deployable)", "-")
        )

    for values, errs, color, label, dash in series:
        ax.errorbar(
            ns,
            values,
            yerr=errs,
            color=color,
            linestyle=dash,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            elinewidth=1,
            capsize=3,
            label=label,
            zorder=3,
        )

    log2_axis(ax, ns)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:.0%}".format(v)))

    drawn = [values for values, _, _, _, _ in series]
    flat = [value for values in drawn for value in values]
    lo, hi = min(flat), max(flat)
    pad = max((hi - lo) * 0.25, 0.03)
    ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))

    ax.set_xlabel("N samples per problem", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title(
        "Accuracy vs. N  —  {} problems, {}".format(
            rows[0]["n_problems"], meta.get("model", "")
        ),
        fontsize=13,
        color=INK,
        pad=14,
        loc="left",
    )

    legend = ax.legend(frameon=False, fontsize=10, loc="lower right", labelcolor=INK_2)
    for text in legend.get_texts():
        text.set_color(INK_2)

    fig.text(
        0.01,
        0.01,
        "Error bars: ±1 binomial SE. Oracle reads the answer key — it bounds "
        "what a perfect selector could reach, and is not an achievable result.",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.035, 0.9, 1))

    # Endpoint labels last: nudging is resolved in display space, so the axes
    # must already be at final size. Name the band here too, for the same reason.
    fig.canvas.draw()
    label_endpoints(
        ax,
        ns[-1],
        [(values[-1], color) for values, _, color, _, _ in series],
        "{:.1%}",
    )
    gaps = [o - m for o, m in zip(oracle, majority)]
    widest = max(range(len(gaps)), key=lambda i: gaps[i])
    # Geometric midpoint: the x axis is log2, so that is the visual midpoint.
    if widest < len(ns) - 1:
        caption_x = (ns[widest] * ns[widest + 1]) ** 0.5
        caption_y = (
            oracle[widest] + oracle[widest + 1] + majority[widest] + majority[widest + 1]
        ) / 4
    else:
        caption_x, caption_y = ns[widest], (oracle[widest] + majority[widest]) / 2
    if gaps[widest] > 0.01:
        ax.annotate(
            "selection loss\n(answer present, not chosen)",
            (caption_x, caption_y),
            textcoords="offset points",
            xytext=(0, 0),
            ha="center",
            va="center",
            fontsize=9,
            color=INK_2,
        )

    fig.savefig(path)
    plt.close(fig)
    print("wrote {}".format(path))


def plot_cost(rows: List[Dict[str, Any]], meta: Dict[str, Any], path: str) -> None:
    ns = [r["n"] for r in rows]

    def usable(values: Optional[List[float]]) -> Optional[List[float]]:
        """Drop a series that divided by zero correct answers at some N."""
        if values is None:
            return None
        if any(value == float("inf") or value != value for value in values):
            return None
        return values

    majority = usable(column(rows, "cost_per_correct"))
    if majority is None:
        print(
            "skipping cost plot: a sweep point had zero correct answers",
            file=sys.stderr,
        )
        return

    # Weighted draws the same samples as majority, so its token spend is
    # identical -- only the number of problems solved differs. Recomputed here
    # rather than stored, since it is a pure function of two existing columns.
    weighted = None
    correct = column(rows, "n_correct_weighted")
    tokens = column(rows, "output_tokens")
    if correct is not None and tokens is not None and all(c > 0 for c in correct):
        weighted = [t / c for t, c in zip(tokens, correct)]

    usc = usable(column(rows, "usc_cost_per_correct"))

    series: List[Tuple[List[float], str, str, str]] = [
        (majority, DEPLOYABLE, "Majority vote", "-")
    ]
    # Same token spend as majority -- only the solved count differs -- so these
    # two lines can coincide exactly. Dashed so neither hides the other.
    if weighted is not None:
        series.append((weighted, WEIGHTED, "Weighted vote", (0, (5, 2))))
    if usc is not None:
        series.append(
            (usc, USC, "Universal self-consistency (+ judge tokens)", "-")
        )

    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=200)
    style_axes(ax)

    for values, color, label, dash in series:
        ax.plot(
            ns,
            values,
            color=color,
            linestyle=dash,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=label,
            zorder=3,
        )

    log2_axis(ax, ns)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    ax.set_ylim(0, max(v for values, _, _, _ in series for v in values) * 1.18)

    ax.set_xlabel("N samples per problem", fontsize=11)
    ax.set_ylabel("Output tokens per correct answer", fontsize=11)
    ax.set_title(
        "Cost per correct answer vs. N  —  {}".format(meta.get("model", "")),
        fontsize=13,
        color=INK,
        pad=14,
        loc="left",
    )

    # A single series needs no legend -- the title names it.
    if len(series) > 1:
        legend = ax.legend(
            frameon=False, fontsize=10, loc="upper left", labelcolor=INK_2
        )
        for text in legend.get_texts():
            text.set_color(INK_2)

    fig.text(
        0.01,
        0.01,
        "Total output tokens ÷ problems solved. Rises once accuracy gains "
        "flatten but token spend keeps doubling.",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.035, 0.9, 1))

    fig.canvas.draw()
    label_endpoints(
        ax,
        ns[-1],
        [(values[-1], color) for values, color, _, _ in series],
        "{:,.0f}",
    )

    # The cheapest point is the practical takeaway, and it belongs to the
    # selector you would actually ship.
    best = min(range(len(majority)), key=lambda i: majority[i])
    if best not in (0, len(ns) - 1):
        ax.annotate(
            "cheapest correct answer\nat N={}".format(ns[best]),
            (ns[best], majority[best]),
            textcoords="offset points",
            xytext=(0, -34),
            ha="center",
            fontsize=9,
            color=INK_2,
        )

    fig.savefig(path)
    plt.close(fig)
    print("wrote {}".format(path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default=os.path.join("results", "run.json"))
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    with open(args.results) as handle:
        sweep = json.load(handle)

    rows = sweep["results"]
    if len(rows) < 2:
        print("need at least 2 values of N to plot a curve", file=sys.stderr)
        return 1

    meta = {"model": sweep.get("model", ""), **sweep.get("meta", {})}
    os.makedirs(args.outdir, exist_ok=True)

    if sweep.get("backend") == "mock":
        print(
            "note: plotting MOCK results -- these describe the simulator, "
            "not a model.",
            file=sys.stderr,
        )

    plot_accuracy(rows, meta, os.path.join(args.outdir, "accuracy_vs_n.png"))
    plot_cost(rows, meta, os.path.join(args.outdir, "cost_per_correct_vs_n.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
