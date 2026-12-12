"""Draw signed, paired High-to-Low timing changes for each pipeline and seed."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import colors, pyplot as plt
from matplotlib.patches import Rectangle

from visual_style import ACCENT, GRID, INK, LIGHT, MUTED, WHITE, output_path, setup


BENCHMARK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK / "analysis"))
from summarize import AXES, METHODS, SEEDS, load_steps, per_seed, summarize


def paired_effects():
    groups = load_steps(BENCHMARK / "results" / "timed_steps.csv.gz")
    cells = {key: per_seed(key, rows) for key, rows in groups.items()}
    summaries = {(s["axis"], s["method"]): s for s in summarize(cells)}
    blocks = {}
    for axis in AXES:
        rows = []
        for method in METHODS:
            row = summaries[axis, method]
            seed_changes = [row[f"mean_step_ms_high_vs_low_pct_{s}"] for s in SEEDS]
            paired_mean = row["mean_step_ms_high_vs_low_pct_mean"]
            np.testing.assert_allclose(paired_mean, np.mean(seed_changes), atol=1e-11)
            rows.append([*seed_changes, paired_mean])
        blocks[axis] = np.array(rows)
    return blocks


def draw():
    setup()
    blocks = paired_effects()
    width, height = 504, 132
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    # A neutral gray denotes a decrease; increasing blue denotes a slowdown.
    # The light densest tone keeps text readable across the whole matrix.
    scale = colors.Normalize(-5, 15)
    palette = colors.LinearSegmentedColormap.from_list(
        "pale_signed_blue", [(0.0, "#D0D2D3"), (.25, "#F6F7F7"), (1.0, LIGHT)],
        N=256,
    )
    assert all(scale.vmin <= a.min() and a.max() <= scale.vmax for a in blocks.values())

    def label(x, y, s, size=9, *, align="left", bold=False, color=INK):
        ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    # Use vector strips so the full heatmap and key stay crisp in the paper.
    key_left, key_right = 321, 498
    edges = np.linspace(scale.vmin, scale.vmax, 121)
    key_x = np.linspace(key_left, key_right, len(edges))
    ax.pcolormesh(key_x, [119, 123], [0.5 * (edges[:-1] + edges[1:])],
                  cmap=palette, norm=scale, shading="flat", edgecolors="face", linewidth=.15)
    for value in [-5, 0, 5, 10, 15]:
        x = key_left + (key_right - key_left) * scale(value)
        ax.vlines(x, 117.0 if value == 0 else 117.5, 124 if value == 0 else 120,
                  color=INK if value == 0 else MUTED, lw=.85 if value == 0 else .45)
        label(x, 112, f"{value:g}".replace("-", "−"), 8, align="center", color=MUTED)
    label(2, 121, "Change in mean step time from Low to High (%)", 10.3, bold=True)

    starts = {"resolution": 85, "count": 298}
    cell_width, cell_height, bottom = 49.5, 21, 5
    mean_gap = 4.5
    for axis, heading in [("resolution", "Image resolution"), ("count", "Image count")]:
        start = starts[axis]
        full_width = 4 * cell_width + mean_gap
        label(start + full_width / 2, 96, heading, 10.2, align="center", bold=True)
        ax.hlines(88, start, start + full_width, color=GRID, lw=.65)
        columns = [start + j * cell_width for j in range(3)]
        columns.append(start + 3 * cell_width + mean_gap)
        for j, (x, name) in enumerate(zip(columns, [*(f"Seed {s}" for s in SEEDS), "Mean"])):
            label(x + cell_width / 2, 77.5, name, 8.1, align="center",
                  bold=j == 3, color=ACCENT if j == 3 else MUTED)
        for i, row in enumerate(blocks[axis]):
            y = bottom + (2 - i) * cell_height
            for j, value in enumerate(row):
                x = columns[j]
                ax.add_patch(Rectangle((x,y), cell_width, cell_height, facecolor=palette(scale(value)),
                                       edgecolor=WHITE, linewidth=.85))
                if value < 0:
                    ax.add_patch(Rectangle((x+1.2,y+1.2), cell_width-2.4, cell_height-2.4,
                                           fc="none", ec=MUTED, lw=.65))
                label(x + cell_width / 2, y + cell_height / 2,
                      f"{value:+.1f}".replace("-", "−"), 9.2, align="center", bold=j == 3)
    label(2, 77.5, "Pipeline", 9, bold=True)
    for i, name in enumerate(["BigMac", "DistTrain", "Optimus-inspired"]):
        label(2, bottom + (2.5 - i) * cell_height, name, 8.7)
    fig.savefig(output_path("paired-seed-effects.pdf"),
                metadata={"Title": "Paired changes in mean step time",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
