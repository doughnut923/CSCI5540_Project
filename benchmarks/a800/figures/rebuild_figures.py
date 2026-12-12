"""Regenerate the five paper figures in the generated directory."""
from pathlib import Path
import subprocess
import sys


def main():
    figures = Path(__file__).resolve().parent
    for script in (
        "fig1_placement.py",
        "fig2_replay.py",
        "fig3_seed_effects.py",
        "fig4_timing.py",
        "fig5_resources.py",
    ):
        subprocess.run([sys.executable, str(figures / script)], check=True)


if __name__ == "__main__":
    main()
