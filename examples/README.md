# Barrier prediction and short kMC runs

Run these examples from the repository root in the `hecc-kmc` environment.
They use the distributed weights, scalers, feature tables, and B1 structure.
Outputs go to `examples/generated/`.

## Migration-barrier inference

```bash
python examples/predict_barriers.py --rows 10
```

The program reads the first ten rows of each feature table in
`ML/model_VZr`, `ML/model_VZr_VC`, and `ML/model_VC`. It loads the matching
model class, scaler, hyperparameters, and trained weights, then predicts each
barrier in eV. These small existing feature tables provide the demo inputs;
no additional DFT calculation or dataset download is needed.

Expected files:

- `examples/generated/barrier_predictions.csv`: 30 records, four columns.
- `examples/generated/barrier_predictions.summary.json`: counts and timing.

The CSV columns are `model`, `configuration_id`, `DFT_barrier_eV`, and
`predicted_barrier_eV`. Compare with the distributed reference file
[`barrier_predictions.csv`](barrier_predictions.csv).
Small floating-point differences may occur across PyTorch versions or platforms.
The additional CPU validation matched the reference within absolute tolerance
`1e-5` eV and relative tolerance `1e-6`.

These rows are taken from the existing datasets; this is an inference example,
not an independent test-set evaluation.

## Short metal and carbon kMC calculations

```bash
python examples/run_kmc_demo.py
```

The metal and carbon drivers each run 100 jumps for equiatomic `(TiZrHf)C` at
2800 K with one worker. Both use the 8,000-site cell, structure seed
`20361117`, and event seed `20363917`. The two runs use one metal vacancy and
one carbon vacancy, respectively.

Expected files under `examples/generated/kmc_demo/`:

- `kmc_metal.xlsx` and `kmc_carbon.xlsx`.
- `kmc_metal.checkpoint.json` and `kmc_carbon.checkpoint.json`.
- `metal_demo.log` and `carbon_demo.log`.
- `summary.json`.

Each workbook has a `Summary` sheet and a `TiZrHf` sheet, with one result row.
The summary reports the diffusivity, correlation factor, jump frequency,
simulated time, random seeds, and measured child-process wall-clock time.
The completed-task checkpoint is not a full atomic-state restart file.

Reference results are provided in
[`kmc_demo_summary.json`](kmc_demo_summary.json)

| Mechanism | Jumps | Example D (m²/s) | Correlation factor | Simulated time (s) |
|---|---:|---:|---:|---:|
| Metal | 100 | 2.1107283e-18 | 0.11 | 2.1985894e-05 |
| Carbon | 100 | 4.8497222e-16 | 0.19 | 1.6528009e-07 |

These 100-jump runs check execution and output. Reported diffusivities can
vary with event order and software environment.

To select another short run length:

```bash
python examples/run_kmc_demo.py --steps 200
```

Changing the number of steps changes the expected numerical outputs. The demo
uses `--fresh` and overwrites only its generated demo files on rerun. A custom
output directory may be supplied with `--output`.

## Environment and observed runtime

The example timings were recorded on Linux x86-64 using Python 3.12.16,
CPU PyTorch 2.6.0, NumPy 1.26.4, scikit-learn 1.3.2, ASE 3.23.0, and DScribe
2.1.1. This additional software-validation environment is distinct from the
authors' Python 3.8.20 / PyTorch 2.0.0 research environment.

Observed child-process wall times in the additional validation environment were
approximately 4.62 s for metal kMC and 8.09 s for carbon kMC, including imports.
Barrier inference took approximately 1.40 s after imports.
