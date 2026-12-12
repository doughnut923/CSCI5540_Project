# Reproduce the paper figures

Run the following from the repository root using Python 3.12. The scripts run on a CPU and write five vector PDFs to `benchmarks/a800/figures/generated/`.

```sh
python3.12 -m venv .venv-figures
. .venv-figures/bin/activate
python -m pip install -r benchmarks/a800/figures/requirements.txt
python benchmarks/a800/figures/rebuild_figures.py
```

Figure 1 is a schematic of the encoder and decoder placement used in the training runs. Figures 2–5 read the [released step measurements](../results/timed_steps.csv.gz) and reuse the [benchmark analysis](../analysis/summarize.py). Each script can also be run individually.

| Figure | Source | Output |
| --- | --- | --- |
| 1. Encoder and decoder placement | [fig1_placement.py](fig1_placement.py) | `pipeline_layout.pdf` |
| 2. Resolution workloads before and during replay | [fig2_replay.py](fig2_replay.py) | `replay-exposure.pdf` |
| 3. Paired timing changes across seeds | [fig3_seed_effects.py](fig3_seed_effects.py) | `paired-seed-effects.pdf` |
| 4. Step-time traces and timing sensitivity | [fig4_timing.py](fig4_timing.py) | `timing-sensitivity.pdf` |
| 5. Step time and peak allocated memory | [fig5_resources.py](fig5_resources.py) | `performance-frontier.pdf` |
