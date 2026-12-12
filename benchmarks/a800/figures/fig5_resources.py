"""Compare step time and peak device allocation across the three workload levels."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visual_style import GRID, INK, LIGHT, MID, MUTED, WHITE, output_path, setup

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK / "analysis"))
from summarize import LEVELS, load_steps, per_seed, summarize


METHODS = (
    ("bigmac", "BigMac", MID),
    ("distrain", "DistTrain", WHITE),
    ("optimus", "Optimus-inspired", LIGHT),
)
METRICS = (
    ("mean_step_ms", "Mean step time (ms)", (0, 900), (0, 400, 800)),
    ("peak_gib", "Max. allocated memory (GiB)", (0, 34), (0, 10, 20, 30)),
)


def draw():
    setup()
    runs = load_steps(BENCHMARK / "results" / "timed_steps.csv.gz")
    summaries = summarize({key: per_seed(key, steps) for key, steps in runs.items()})
    values = {(row["axis"], row["method"]): row for row in summaries}
    width, height = 504, 180
    fig = plt.figure(figsize=(width / 72, height / 72))
    handles = [Patch(facecolor=fill, edgecolor=MUTED, linewidth=.55, label=name)
               for _, name, fill in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.004),
               ncol=3, frameon=False, borderaxespad=0, columnspacing=1.8,
               handlelength=1.45, handleheight=.68, handletextpad=.6, fontsize=9.2)

    panel_width, panel_height = 219, 50
    column_left = (33, 276)
    for x, (_, title, _, _) in zip(column_left, METRICS):
        fig.text((x + panel_width / 2) / width, 158 / height, title,
                 ha="center", va="center", fontsize=10, weight="bold")

    workloads = (
        ("resolution", "Image resolution", 142, 83),
        ("count", "Image count", 74, 15),
    )
    for r, (axis, display_name, label_y, bottom) in enumerate(workloads):
        # Each workload heads a pair of metric panels. The headings use vertical
        # space between rows, leaving both columns free to use the full width.
        fig.text(.5, label_y / height, display_name, ha="center", va="center",
                 fontsize=8.8, color=MUTED, weight="bold")
        for start, end in ((8, 207), (297, width - 8)):
            fig.add_artist(Line2D([start / width, end / width],
                                  [label_y / height] * 2, transform=fig.transFigure,
                                  color=GRID, lw=.44))
        for x, (metric, _, ylim, ticks) in zip(column_left, METRICS):
            ax = fig.add_axes((x / width, bottom / height,
                               panel_width / width, panel_height / height))
            for (key, _, fill), offset in zip(METHODS, (-.255, 0, .255)):
                row = values[axis, key]
                data = [row[f"{level}_{metric}"] for level in LEVELS]
                xs = [i + offset for i in range(len(LEVELS))]
                ax.bar(xs, data, width=.145, color=fill, edgecolor=MUTED,
                       linewidth=.55, zorder=2)
                if metric == "mean_step_ms":
                    deviations = [row[f"{level}_{metric}_sd"] for level in LEVELS]
                    ax.errorbar(xs, data, yerr=deviations, fmt="none", ecolor=MUTED,
                                elinewidth=.65, capsize=2.0, capthick=.65, zorder=3)
                    tops = [value + sd for value, sd in zip(data, deviations)]
                    labels = [f"{value:.0f}" for value in data]
                else:
                    tops = data
                    labels = [f"{value:.1f}" for value in data]
                for center, top, label in zip(xs, tops, labels):
                    ax.annotate(label, (center, top), xytext=(0, 2.1),
                                textcoords="offset points", ha="center", va="bottom",
                                color=INK, fontsize=7.2, zorder=4)
            ax.set(xlim=(-.45, 2.45), ylim=ylim, xticks=range(len(LEVELS)), yticks=ticks)
            ax.set_xticklabels([level.title() for level in LEVELS])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_linewidth(.6)
            ax.tick_params(length=2.3, width=.55, pad=2.5, colors=MUTED)
            ax.tick_params(axis="x", labelbottom=r == 1, bottom=r == 1)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.32, color=GRID, alpha=.55)
    fig.savefig(output_path("performance-frontier.pdf"),
                metadata={"Title": "Pipeline cost at three workload levels",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
