"""Draw the measured image-count step traces and the paired timing summaries."""
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visual_style import ACCENT, GRID, INK, LIGHT, MID, MUTED, WHITE, output_path, setup

BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK / "analysis"))
from summarize import SEEDS, load_steps, per_seed

WIDTH, HEIGHT = 504, 173
METRICS = ("mean_step_ms", "median_step_ms", "mean_after_first_12_ms")


def axes_at(fig, left, bottom, right, top):
    return fig.add_axes((left/WIDTH, bottom/HEIGHT, (right-left)/WIDTH, (top-bottom)/HEIGHT))


def text_at(fig, x, y, words, **options):
    style = {"color": INK, "fontsize": 8.6, "va": "center"}
    fig.text(x/WIDTH, y/HEIGHT, words, **(style | options))


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(.67)
    ax.tick_params(length=2.6, width=.65, pad=3, labelsize=8.25, colors=INK)


def trace_panel(fig, groups):
    text_at(fig, 5.5, 164, "(a)  BigMac update times", fontsize=10.0, weight="bold")
    ax = axes_at(fig, 34, 27, 213, 113)
    style_axes(ax)
    first = {}
    for level, color, line, marker, offset in (
        ("low", MID, (0, (3.4, 2)), "D", 0), ("high", ACCENT, "-", "|", 3)
    ):
        rows = groups["count", "bigmac", level, 1234]
        steps = [int(r["measured_step"]) for r in rows]
        times = [float(r["step_ms"]) / 1000 for r in rows]
        assert steps == list(range(1, 49))
        first[level] = times[0]
        ax.plot(steps[1:], times[1:], color=color, ls=line, lw=1.08, marker=marker,
                ms=3.2 if level == "low" else 4.7, mec=color, mfc=WHITE if level == "low" else ACCENT,
                mew=.68, markevery=(offset, 7), solid_joinstyle="round")
    ax.set(xlim=(1.2, 48.8), ylim=(.687, 1.055), xticks=(2, 12, 24, 36, 48),
           yticks=(.7, .8, .9, 1.), ylabel="Step time (s)", xlabel="Timed update (2–48)")
    ax.set_yticklabels(("0.7", "0.8", "0.9", "1.0"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.35, alpha=.55)
    ax.xaxis.labelpad = 3
    ax.yaxis.labelpad = 1.4

    # The first measured update is reported as its own observation, on a separate line.
    text_at(fig, 34, 147, "First timed update after warm-up", fontsize=8.25, color=MUTED)
    for x, level, marker, color, dash in ((34, "low", "D", MID, (0,(3.4,2))),
                                           (120, "high", "|", ACCENT, "-")):
        key = Line2D(((x+1)/WIDTH, (x+8)/WIDTH, (x+15)/WIDTH), (133/HEIGHT,)*3,
                     transform=fig.transFigure, color=color, ls=dash, marker=marker,
                     markevery=[1], ms=3.6 if level == "low" else 5, mec=color,
                     mfc=WHITE if level == "low" else ACCENT, mew=.7, lw=1.05)
        fig.add_artist(key)
        text_at(fig, x+19, 133, f"{level.title()}  {first[level]:.2f} s",
                weight="bold" if level=="high" else "normal")
    fig.add_artist(Line2D([34/WIDTH, 213/WIDTH], [122/HEIGHT]*2,
                          transform=fig.transFigure, color=GRID, lw=.55))


def statistic_panel(fig, cells):
    text_at(fig, 235, 164, "(b)  Step-time change by statistic", fontsize=10.0, weight="bold")
    text_at(fig, 235, 147, "Paired changes across three seeds", fontsize=8.25, color=MUTED)
    fig.add_artist(Line2D([235/WIDTH, 496/WIDTH], [122/HEIGHT]*2,
                          transform=fig.transFigure, color=GRID, lw=.55))
    ax = axes_at(fig, 280, 27, 496, 115)
    style_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set(xlim=(-3.7, 12.45), ylim=(-.49, 2.49), xticks=(-3, 0, 3, 6, 9, 12),
           yticks=(2, 1, 0), xlabel="Change from Low to High (%)")
    ax.set_yticklabels(("Full mean\n1–48", "Median\n1–48", "Late mean\n13–48"),
                       linespacing=1.0)
    ax.xaxis.labelpad = 3
    ax.axvline(0, color=MUTED, lw=.78, zorder=1)
    for y in (.5, 1.5):
        ax.axhline(y, color=GRID, lw=.36, zorder=0)

    models = (("bigmac", "BigMac", MID), ("distrain", "DistTrain", WHITE),
              ("optimus", "Optimus-inspired", LIGHT))
    handles = []
    for method_index, (method, name, fill) in enumerate(models):
        values = [mean(100 * (cells["count", method, "high", seed][metric]
                              / cells["count", method, "low", seed][metric] - 1)
                       for seed in SEEDS) for metric in METRICS]
        handles.append(Patch(facecolor=fill, edgecolor=MUTED, linewidth=.6, label=name))
        ys = [row + .265 * (1 - method_index) for row in (2, 1, 0)]
        bars = ax.barh(ys, values, height=.17, color=fill, edgecolor=MUTED,
                       linewidth=.55, zorder=2)
        labels = [f"{value:+.1f}".replace("-", "−") for value in values]
        ax.bar_label(bars, labels=labels, padding=2.5, fontsize=7.8, color=INK)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(235/WIDTH, 133/HEIGHT),
               borderaxespad=0, borderpad=0, ncol=3, fontsize=8.0,
               handletextpad=.42, handlelength=1.1, columnspacing=1.15)


def main():
    setup()
    groups = load_steps(BENCHMARK / "results" / "timed_steps.csv.gz")
    cells = {key: per_seed(key, rows) for key, rows in groups.items()}
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
    trace_panel(fig, groups)
    statistic_panel(fig, cells)
    fig.savefig(output_path("timing-sensitivity.pdf"), metadata={"Title": "Image-count timing and summary sensitivity"})
    plt.close(fig)


if __name__ == "__main__":
    main()
