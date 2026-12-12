"""Draw encoder work and decoder placement for one measured optimizer update."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from visual_style import ACCENT, GRID, INK, MUTED, PALE, WHITE, output_path, setup


def draw(output):
    setup()
    width, height = 504, 123
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, value, size=9.0, color=INK, bold=False, align="left"):
        ax.text(x, y, value, fontsize=size, color=color, va="center", ha=align,
                fontweight="bold" if bold else "normal")

    # Entries follow GPU rank. "sync" denotes an idle encoder replica that
    # participates in gradient synchronization. Zero denotes an absent stage.
    symmetric_decoder = (2, 4, 4, 4, 4, 4, 4, 2)
    cases = (
        ("BigMac", "Local on GPU 0", (4, 0, 0, 0, 0, 0, 0, 0), symmetric_decoder),
        ("DistTrain", "GPU 0 → GPU 1", (4, 0, 0, 0, 0, 0, 0, 0), (0, 4, 4, 4, 4, 4, 4, 4)),
        ("Optimus-inspired", "GPUs 0–3 → GPU 0", (1, 1, 1, 1, "sync", "sync", "sync", "sync"), symmetric_decoder),
    )
    left, cell = 185, 39.6
    label(3, 7.4, "Pipeline", bold=True)
    label(93, 7.4, "Work per GPU", bold=True)
    for rank in range(8):
        label(left + (rank + 0.5) * cell, 7.4, f"GPU {rank}", size=8.1, bold=True, align="center")
    ax.plot([1, width - 1], [15, 15], color=ACCENT, lw=0.9)

    for index, (name, route, encoder, decoder) in enumerate(cases):
        assert sum(x for x in encoder if isinstance(x, int)) == 4
        assert sum(decoder) == 28
        top = 16.5 + index * 30.5
        encoder_y, decoder_y = top + 6.4, top + 19.6
        label(3, encoder_y, name, size=8.8, bold=True)
        label(3, decoder_y, route, size=8.1, color=MUTED)
        label(93, encoder_y, "Encoder microbatches", size=8.0)
        label(93, decoder_y, "Decoder layers", size=8.0)
        for rank, (batches, layers) in enumerate(zip(encoder, decoder)):
            x = left + rank * cell
            center = x + cell / 2
            if batches == "sync":
                ax.add_patch(Rectangle((x + 1, encoder_y - 5.6), cell - 2, 11.2,
                                       facecolor=WHITE, edgecolor=MUTED, lw=0.62,
                                       linestyle=(0, (2.2, 1.3))))
                label(center, encoder_y, "sync only", size=7.7, color=MUTED, align="center")
            elif batches:
                ax.add_patch(Rectangle((x + 1, encoder_y - 5.6), cell - 2, 11.2,
                                       facecolor=ACCENT, edgecolor="none"))
                label(center, encoder_y, str(batches), size=8.8, color=WHITE, bold=True, align="center")
            else:
                label(center, encoder_y, "–", color=MUTED, align="center")

            if layers:
                ax.add_patch(Rectangle((x + 1, decoder_y - 5.6), cell - 2, 11.2,
                                       facecolor=PALE, edgecolor="none"))
            label(center, decoder_y, str(layers) if layers else "–", size=9.1, align="center")
        if index < len(cases) - 1:
            ax.plot([1, width - 1], [top + 28, top + 28], color=GRID, lw=0.55)
    ax.plot([1, width - 1], [107.4, 107.4], color=GRID, lw=0.7)
    label(3, 115.5, "Counts are per update. All eight Optimus-inspired replicas synchronize encoder gradients.",
          size=8.2, color=MUTED)
    fig.savefig(output, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw(output_path("pipeline_layout.pdf"))
