# Constrained MPS for the triangular quantum dimer model

Compute low-energy states on triangular cylinders with pinned monomers using
TeNPy's two-site DMRG. Local dimer constraints and binary parities are encoded
in conserved tensor charges. Measurements include energies, dimer densities,
connected correlations, entropies and Schmidt weights. Independent ED and RK
benchmarks check numerical consistency.

## Installation

Requires Python 3.10--3.12. Run all commands from this directory.

Create the environment with a Python version in this range:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/WSL/macOS (Bash), or
`.\.venv\Scripts\Activate.ps1` on Windows (PowerShell). Then install:

```bash
python -m pip install -c requirements-verified.txt -e .
```

## Calculations

Run a small calculation and compare it with exact diagonalization:

```bash
python scripts/run.py single --name small_check --validate-ed
```

Recompute a configured state, following its initialization and continuation steps:

```bash
python scripts/run.py replay --state 12x4_g0p9_r5
```

State names and parameters are defined in `configs/replay.json`. To preview all
configured calculations, or execute them:

```bash
python scripts/run.py replay --state all --dry-run
python scripts/run.py replay --state all
```

Run a sector search with independent-start and bond-dimension controls:

```bash
python scripts/run.py scan --case 12x4_g0p9_r5
```

Cases are defined in `configs/scans.json`. Production calculations can take a
long time. Results and resumable checkpoints are written to `output/`.

## Measurements

Measure a recalculated state or a checkpoint:

```bash
python scripts/run.py measure --state 12x4_g0p9_r5 --name measurements/r5
python scripts/run.py measure --checkpoint output/small_check/state.h5 --name measurements/small
```

## Tests and benchmarks

Run the scientific tests, the neutral 4x4 RK benchmark, or complete-basis 8x4 ED:

```bash
python -m unittest discover -s tests -v
python scripts/run.py rk
python scripts/run.py ed
```

After recalculating the 8x4 states, compare their energies with complete-basis ED:

```bash
python scripts/run.py ed --mps-index output/replay/index.json
```

The ED comparison records absolute errors and uses an acceptance threshold of 1e-8.
