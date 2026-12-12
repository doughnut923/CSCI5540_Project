"""Draw prepared and timed resolution workloads from the bundled update trace."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

from visual_style import ACCENT, LIGHT, MID, MUTED, WHITE, output_path, setup

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK / "analysis"))
from summarize import LEVELS, SAMPLE_COLUMNS, SEEDS, load_steps


def workload_distribution(rows):
    """One count per distinct sample for preparation and per update for timing."""
    tokens_by_id = {}
    updates = Counter()
    for row in rows:
        tokens = int(row["visual_tokens_per_sample"])
        for key in SAMPLE_COLUMNS:
            sample_id = row[key]
            if tokens_by_id.setdefault(sample_id, tokens) != tokens:
                raise ValueError(f"Token budget changed for sample {sample_id}")
        # Every timed update contains exactly four same-bucket sample visits.
        updates[tokens] += 1
    return Counter(tokens_by_id.values()), updates


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(length=2.6, width=.6, pad=2.8, colors=MUTED)


def legend(ax, handles):
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.065),
              fontsize=8.0, ncol=2, borderpad=0, borderaxespad=0,
              columnspacing=1.15, handlelength=1.1, handletextpad=.42)


def bars(ax, workloads):
    for j, (color, edge) in enumerate(((LIGHT, MID), (ACCENT, ACCENT))):
        for i, level in enumerate(LEVELS):
            x = i + (-.16 if j == 0 else .16)
            value = mean(workloads[level][j].elements())
            ax.bar(x, value, width=.155, color=color, edgecolor=edge, linewidth=.55)
            ax.annotate(f"{value:.1f}".removesuffix(".0"), (x, value),
                        xytext=(0, 2.8), textcoords="offset points", ha="center",
                        va="bottom", fontsize=8.35)
    ax.set(xlim=(-.54, 2.54), ylim=(0, 252), xticks=range(3),
           xticklabels=[s.title() for s in LEVELS], yticks=(0, 50, 100, 150, 200),
           xlabel="Resolution workload", ylabel="Visual tokens per sample")
    legend(ax, [Patch(facecolor=LIGHT, edgecolor=MID, linewidth=.5,
                      label="Prepared samples"),
                Patch(facecolor=ACCENT, label="Timed visits")])


def bucket_shares(ax, counts, updates):
    budgets = sorted(counts)
    positions = list(reversed(range(len(budgets))))
    prepared = [100 * counts[k] / sum(counts.values()) for k in budgets]
    timed = [100 * updates[k] / sum(updates.values()) for k in budgets]
    assert len(set(updates.values())) == 1  # Replay gives every bucket equal time slots.
    prepared_bars = ax.barh([y + .155 for y in positions], prepared, height=.19,
                            color=LIGHT, edgecolor=MID, linewidth=.55,
                            label="Prepared samples")
    timed_bars = ax.barh([y - .155 for y in positions], timed, height=.19,
                         color=ACCENT, edgecolor=ACCENT, linewidth=.55,
                         label="Timed updates")
    for series in (prepared_bars, timed_bars):
        ax.bar_label(series, fmt="%.1f", padding=2.5, fontsize=8.0)
    ax.set(xlim=(0, 50.5), ylim=(-.52, len(budgets) - .48), xticks=range(0, 51, 10),
           yticks=positions, yticklabels=[f"{k} tokens" for k in budgets],
           xlabel="Share of samples or updates (%)")
    ax.tick_params(axis="y", length=0)
    legend(ax, [prepared_bars, timed_bars])


def main():
    setup()
    groups = load_steps(BENCHMARK / "results" / "timed_steps.csv.gz")
    workloads = {
        level: workload_distribution(groups["resolution", "bigmac", level, SEEDS[0]])
        for level in LEVELS
    }
    counts, updates = workloads["high"]
    assert sum(counts.values()) == 375 and sum(updates.values()) == 129
    assert (counts[392], updates[392]) == (45, 43)
    fig = plt.figure(figsize=(7, 157 / 72), facecolor=WHITE)
    fig.text(.011, .923, "(a)  Visual work per sample", fontsize=10.0, weight="bold")
    fig.text(.512, .923, "(b)  Bucket shares in the High workload",
             fontsize=10.0, weight="bold")
    left = fig.add_axes([.076, .193, .387, .566])
    right = fig.add_axes([.609, .193, .373, .566])
    clean_axes(left)
    clean_axes(right)
    bars(left, workloads)
    bucket_shares(right, counts, updates)
    fig.savefig(output_path("replay-exposure.pdf"),
                metadata={"Title": "Resolution workloads before and during replay",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
