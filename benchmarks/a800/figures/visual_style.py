"""Shared print palette and typography for the five report figures."""
import os
from pathlib import Path

import matplotlib as mpl


INK = "#1C2F3C"
ACCENT = "#285B75"
MID = "#598298"
LIGHT = "#B4CBD7"
PALE = "#E4EDF1"
GRID = "#C9D6DD"
WHITE = "#FFFFFF"
MUTED = "#485F6C"


def output_path(filename):
    directory = Path(__file__).resolve().parent / "generated"
    directory.mkdir(exist_ok=True)
    return directory / filename


def setup():
    # Keep export timestamps stable when regenerating the archived figures.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.facecolor": WHITE,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "grid.color": GRID,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
    })
