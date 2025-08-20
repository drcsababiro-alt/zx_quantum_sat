# ZX→SAT/PBO T-Depth Optimizer

This repository contains two Python modules:
- `vqc_tdepth_sat.py`: the **optimizer pipeline** (ZX→SAT/PBO) with safe reconstruction and reporting.
- `run.py`: the **paper-focus runner** that orchestrates experiments (QAOA, Grover variants, baseline suite) and aggregates results.

## Features

- Exact **minimum T-layer** search via SAT with binary search.
- Optional **MaxSAT/PBO** refinement within the optimal number of layers (min-sum of layer indices).
- **Safe retiming** and reconstruction with Grover-specific local commutation rules (H–MCX–H sandwich, X-normalization, RZ merge).
- Optional **ZX-extracted** fallback scheduling path.
- Baselines: **tket**, **PyZX (T-par-like)**, optional **MQT-QCEC** equivalence check.
- Suite packaging, plotting, and LaTeX/CSV reporting utilities.

## Installation

Python 3.10+ recommended.

```bash
pip install qiskit==1.* numpy pandas networkx matplotlib pysat mqt.qcec pyzx
# Optional baselines:
pip install pytket
# Optional LaTeX templating:
pip install jinja2 packaging
```

> Note: `t-par` is not required. A PyZX-based **T-par-like** baseline is included.

## Quick Start

### 1) Run the mini QAOA sanity suite
```bash
python run.py
```
This creates `artifacts_paper_focus/run_<timestamp>/...` with per-instance artifacts.

### 2) Full control via CLI
The runner has three main subcommands (see `run.py` for parameters):

- **QAOA mini (default in main)** — quick sanity plots.
- **Grover A/B grid** — compares baseline (rules off) vs variants (rules on) across sizes.
- **Baseline snapshot** — runs a general suite from a YAML spec and enriches baselines.

Outputs include:
- `metrics.csv` per instance
- `suite_metrics.csv` per suite
- `grover_ab_compare_<variant>.csv` for A-vs-B comparisons
- plots (`.png`/`.pdf`) and LaTeX tables (`.tex`) when applicable

## Using the Pipeline Directly

```python
from vqc_tdepth_sat import Config, run_instance

cfg = Config(out_dir="artifacts_ultra", pbo_strategy="maxsat", cegis_max_rounds=3)
row, _ = run_instance(
    kind="qaoa", graph="ring", n=6, p=2, depth=0,
    cfg=cfg, idir="artifacts_ultra/qaoa_ring_n6_p2",
    source_tag="qaoa"
)
print(row)  # dict with metrics
```

### YAML-driven suites
```python
from vqc_tdepth_sat import suite
suite("benchmarks_ultra.yaml", outdir="artifacts_ultra")
```

## Reproducibility & Proof Artifacts

- SAT DIMACS files are written if `Config.write_dimacs=True`.
- Constructed circuits are saved as QASM (`original.qasm`, `transpiled.qasm`, `retimed*.qasm`).
- `graph_params.json` and `zx_stats.json` summarize the intermediate structures.
- `metrics.csv` holds all numeric results; `suite_metrics.csv` aggregates across a suite.

## Baselines

- **tket**: enabled when `pytket` is installed.
- **PyZX (T-par-like)**: always attempted if PyZX is present (no external `t-par` package required).
- **MQT-QCEC**: if installed, provides an additional equivalence verdict.

## Citing

If you use this code in academic work, please cite the accompanying paper (ZX→SAT/PBO T-depth optimization).

## License

MIT (or project-specific) — add your preferred license here.
