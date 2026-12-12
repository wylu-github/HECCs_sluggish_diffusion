# Diffusion in high-entropy carbide ceramics

Code and supporting computational files for **“Unveiling the existence and origin
of sluggish diffusion in high-entropy ceramics”**.

This repository contains migration-barrier regression models, vacancy-mediated
kinetic Monte Carlo (kMC) simulations, and nested crystal graph neural network
(NCGNN)-assisted Metropolis Monte Carlo (MMC) calculations of chemical
short-range order (SRO) in carbides containing Ti, Zr, Hf, Nb, and Ta.

## Repository contents

| Location | Contents |
|---|---|
| `ML/model_VZr/` | M–VM training and tuning scripts, labeled features, trained weights, scaler, and predictions |
| `ML/model_VZr_VC/` | M–VMC training and tuning scripts, labeled features, trained weights, scaler, and predictions |
| `ML/model_VC/` | C–VC training and tuning scripts, labeled features, trained weights, scaler, and predictions |
| `kMC/model/` | Shared kMC modules, migration-barrier models, scalers, parameters, and the initial B1 structure |
| `kMC/code/` | Batch drivers for metal and carbon diffusion |
| `kMC/results/` | Previously computed diffusion results, logs, and checkpoint files |
| `SRO/NCGNN/` | NCGNN architecture, training and prediction scripts, elemental embeddings, and training histories |
| `SRO/NCGNN_MC/2000/` | MMC scripts, initial structure, and archived results at 2000 K |
| `SRO/NCGNN_MC/2800/` | MMC scripts, initial structure, and archived results at 2800 K |
| `SRO/NCGNN_MC/3600/` | MMC scripts, initial structure, and archived results at 3600 K |
| `examples/` | Small demonstrations and reference outputs |
| `tools/` | Environment inspection, demonstration validation, and dataset extraction utilities |
| `docs/` | Algorithm descriptions, model card, environment information, and reproducibility documentation |

### Model naming

The filenames retain the following historical labels:

| File label | Migration mechanism |
|---|---|
| `VZr` | M–VM: metal atom–metal vacancy exchange |
| `VZr_VC` | M–VMC: metal migration in the presence of a neighboring carbon vacancy |
| `VC` | C–VC: carbon atom–carbon vacancy exchange |
| `VC_VZr` | C–VMC: carbon migration in the presence of a neighboring metal vacancy |

`VZr` is a historical filename and does not restrict the migrating metal to Zr.

The first three model folders contain the training scripts, labeled feature
tables, trained weights, scalers, and prediction workbooks. A fourth C–VMC
checkpoint is provided under `kMC/model/`, but its corresponding training
dataset and training scripts are not included in the current repository.

## Data and model availability

The distributed files support the three barrier-prediction demonstrations,
short metal and carbon kMC calculations, and analysis of the archived MMC
results.

Full NCGNN training and new NCGNN-assisted MMC calculations additionally require:

- The graph dataset containing the DFT configurational energies.
- The corresponding training and validation partitions.
- The trained NCGNN energy checkpoint, `best.pth.tar`.
- The matching elemental embedding and architecture parameters.

The large graph dataset and trained NCGNN checkpoint are not included in the
current repository. Their persistent download links and file information will
be documented in [DATA_AVAILABILITY.md](docs/DATA_AVAILABILITY.md) when deposited.

The learning-history JSON files under `SRO/NCGNN/` are training records and
cannot substitute for the graph dataset.

For a detailed inventory, see
[DATA_AVAILABILITY.md](docs/DATA_AVAILABILITY.md).

## System requirements

### Software

The small demonstrations were tested using:

| Software | Version |
|---|---|
| Python | 3.12.16 |
| PyTorch | 2.6.0, CPU |
| NumPy | 1.26.4 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| scikit-learn | 1.3.2 |
| joblib | 1.5.3 |
| Matplotlib | 3.10.8 |
| openpyxl | 3.1.5 |
| ASE | 3.30.0 |
| DScribe | 2.1.3 |

The SRO modules additionally require `pymatgen`, `tqdm`, and `torch-scatter`.

The supplied scalers were saved using scikit-learn 1.3.2. Using the same
version avoids assuming compatibility with a different serialization format.

The complete documentation-validation environment is recorded in:

- [environment_validation.md](docs/environment_validation.md)
- [environment_validation.json](docs/environment_validation.json)
- [validation_environment_packages.txt](docs/validation_environment_packages.txt)

These records describe the environment used for the software checks, not the
historical production environment used for the manuscript calculations.

### Hardware and operating system

The demonstrations were tested on Linux x86-64 using CPU execution. A GPU is
not required for the barrier-prediction and short kMC demonstrations.

NCGNN training may benefit from a CUDA-capable GPU. Windows and macOS have
not been tested in this documentation release.

VASP is not required for the included demonstrations. It is a separate,
licensed dependency for generating new DFT training labels.

## Installation

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/wylu-github/HECCs_sluggish_diffusion.git
cd HECCs_sluggish_diffusion

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

Install CPU PyTorch and the core dependencies:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-core.txt
```

For the SRO modules, additionally install:

```bash
python -m pip install -r requirements-sro.txt
python -m pip install --only-binary=:all: torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

The `torch-scatter` package must match the installed PyTorch and CPU/CUDA
versions. For GPU installations, follow the corresponding instructions:

- PyTorch: https://pytorch.org/get-started/locally/
- torch-scatter: https://github.com/rusty1s/pytorch_scatter#installation

Installation time on a normal desktop has not yet been benchmarked.

### Inspecting the computational environment

Run the following command in each environment used for the calculations:

```bash
python tools/inspect_environment.py \
    --output environment_report.json \
    --markdown environment_report.md
```

The report includes the operating system, Python and package versions, CPU,
memory, and available GPU information.

On a cluster, run the script on the actual compute node. A login-node report
does not identify the hardware available to the original calculation.

## Demonstrations

Run the following commands from the repository root unless otherwise stated.

Generated outputs are written to `examples/generated/`, preserving the
distributed model weights and archived calculation results.

### 1. Migration-barrier prediction

```bash
python examples/predict_barriers.py --rows 10
```

This demonstration:

1. Reads ten real feature rows from each of the three supplied training folders.
2. Loads the corresponding scaler and trained model.
3. Predicts the migration barriers on the CPU.
4. Exports the reference DFT barriers and predicted barriers.

Expected outputs:

- `examples/generated/barrier_predictions.csv`
- `examples/generated/barrier_predictions.summary.json`

The CSV contains 30 rows with the following columns:

- Model label.
- Configuration identifier.
- DFT migration barrier in eV.
- Predicted migration barrier in eV.

Reference predictions are provided in:

```text
examples/expected/barrier_predictions.csv
```

These existing dataset rows are used to demonstrate software execution.
They do not constitute an independent model evaluation.

### 2. Metal-vacancy kMC

Run a short calculation for equiatomic `(TiZr)C` at 2800 K:

```bash
python kMC/code/run_vme_all_systems_temperatures.py \
    --workdir kMC/model \
    --systems TiZr \
    --temperatures 2800 \
    --steps 100 \
    --workers 1 \
    --msd-interval 10 \
    --output examples/generated/kmc_metal.xlsx \
    --fresh
```

Expected outputs:

- `examples/generated/kmc_metal.xlsx`
- `examples/generated/kmc_metal.checkpoint.json`

The workbook contains `Summary` and `TiZr` sheets.

### 3. Carbon-vacancy kMC

```bash
python kMC/code/run_vc_all_systems_temperatures.py \
    --workdir kMC/model \
    --systems TiZr \
    --temperatures 2800 \
    --steps 100 \
    --workers 1 \
    --output examples/generated/kmc_carbon.xlsx \
    --fresh
```

Expected outputs:

- `examples/generated/kmc_carbon.xlsx`
- `examples/generated/kmc_carbon.checkpoint.json`

The kMC outputs include:

- Tracer diffusion coefficient in m²/s.
- Correlation factor.
- Elapsed simulated time in seconds.
- Jump frequency in s⁻¹.
- Number of jumps.
- Random seeds.

The 100-step examples demonstrate program execution and are not converged
production diffusivities.

The checkpoint files record completed tasks. They do not contain the full
atomic state needed to resume an interrupted trajectory.

### 4. Analysis of archived MMC results

```bash
python examples/analyze_archived_sro.py
```

This exports the previously computed energies and SRO parameters at 2000,
2800, and 3600 K to:

```text
examples/generated/archived_sro/
```

Each temperature has 10,000 energy records and 25 ordered metal-pair SRO columns.

This demonstration analyzes existing results. It does not rerun MMC and does
not require the NCGNN checkpoint.

### Demonstration runtimes

The following wall times were measured in the documentation-validation
environment and include process startup and imports:

| Demonstration | Measured wall time |
|---|---:|
| Barrier prediction: three models, ten rows each | 3.06 s |
| Metal kMC: 100 jumps | 3.70 s |
| Carbon kMC: 100 jumps | 7.91 s |
| Export of three archived MMC runs | 4.70 s |

Actual runtimes depend on hardware, software versions, and system load.

Run the demonstrations and output checks together using:

```bash
python tools/validate_demos.py
```

See [VALIDATION.md](docs/VALIDATION.md) for the test environment, validation
scope, and expected outputs.

## Migration-barrier model training

### Input format

Each `features.xlsx` workbook contains:

- First column: configuration identifier.
- Intermediate columns: numerical input features.
- Last column: DFT migration barrier in eV.

Feature column order must remain unchanged.

| Model folder | Number of input features | Number of labeled rows |
|---|---:|---:|
| `ML/model_VZr/` | 50 | 650 |
| `ML/model_VZr_VC/` | 65 | 650 |
| `ML/model_VC/` | 45 | 350 |

### Training commands

Run the original scripts from the corresponding model directory:

```bash
cd ML/model_VZr

python hyperparameter_tuning.py
MPLBACKEND=Agg python train_and_evaluate.py
```

The same commands apply to `ML/model_VZr_VC/` and `ML/model_VC/`.

Hyperparameter tuning evaluates 27 combinations using five-fold shuffled
cross-validation and 100 epochs per fold. Final training uses 100 epochs.

These programs overwrite their associated parameter files, prediction
workbooks, scalers, and/or trained weights. Use a separate working copy when
preserving the distributed files.

### Model architecture and evaluation

The supplied legacy model definitions apply two affine layers without an
activation between them. Although a ReLU module is declared, it is not used
in the corresponding `forward()` functions.

The current training scripts standardize the feature tables before splitting,
and the tuning scripts operate on the full feature tables. These details
must be considered when interpreting the reported evaluation.

See:

- [MODEL_CARD.md](docs/MODEL_CARD.md)
- [ALGORITHMS.md](docs/ALGORITHMS.md)
- [REPRODUCIBILITY_REVIEW.md](docs/REPRODUCIBILITY_REVIEW.md)

Changing preprocessing or adding an activation changes the training workflow
or model behavior and requires a separate evaluation.

## kMC calculations

### Input structure and geometry

The supplied structure is:

```text
kMC/model/POSCAR_101010_ZrC
```

It contains an initial B1 lattice with 4,000 carbon sites and 4,000 metal
sites in a 45 Å cubic simulation cell.

Metal identities are assigned according to the requested composition.

The feature definitions and neighbor-shell distances assume a B1 lattice
parameter of 4.5 Å. Changing the input cell alone does not automatically
adapt the feature definitions.

The default `atom_num=4000` is the nominal sublattice normalization used by
the distributed drivers.

### Temperature-dependent diffusion

The metal and carbon temperature drivers support all 25 equiatomic
combinations containing two, three, or four metals selected from:

```text
Ti, Zr, Hf, Nb, Ta
```

Default temperatures are:

```text
3600, 3200, 2800, 2400, 2000 K
```

Examples of valid system labels are:

```text
TiZr
TiZrHf
TiZrHfNb
```

Multiple systems can be selected using:

```bash
--systems TiZr,TiZrHf
```

These batch selectors do not accept single-element or five-element system
names.

Increase `--steps` for longer calculations and select `--workers` according
to the available CPU resources.

### Carbon-vacancy-dependent metal diffusion

```bash
python kMC/code/run_vme_all_systems_carbon_content.py \
    --workdir kMC/model \
    --systems TiZr \
    --temperature 2800 \
    --contents 0,100,200,300,400,500,600 \
    --steps 100000 \
    --workers 1 \
    --output examples/generated/kmc_carbon_content.xlsx \
    --fresh
```

The vacancy counts correspond to 0–15% of the 4,000 carbon-sublattice sites.

Without an explicit `--systems` argument, this driver uses the 20 equiatomic
two- and three-metal combinations.

Use distinct output paths when changing temperatures, seeds, or other
simulation settings, because checkpoint keys do not encode every parameter.

### Direct configuration-based execution

The direct entry point:

```text
kMC/model/fast_kmc.py
```

uses its `RUN_CONFIG` dictionary rather than the batch command-line options.
Supported metal fractions and other settings can be edited in that dictionary.

The carbon batch driver uses the C–VC model. The presence of a C–VMC checkpoint
does not mean that this driver invokes it.

### Vacancy-environment scope

The distributed carbon-vacancy placement routine imposes an initial minimum
distance between carbon vacancies.

This spacing rule is not equivalent to explicitly enforcing at most one carbon
vacancy in every migrating metal atom's first-neighbor shell. The actual
production implementation and the stated modeling constraints should therefore
be checked together.

See [REPRODUCIBILITY_REVIEW.md](docs/REPRODUCIBILITY_REVIEW.md) for details.

## NCGNN training and prediction

### Required files

Full training requires the graph dataset and its split files:

```text
TiZrHfNbTa.json
TiZrHfNbTa_train.json
TiZrHfNbTa_val.json
onehot-embedding.json
```

Each graph record contains lattice parameters, a compositional graph mapping,
and an energy target.

The energy target is expressed in eV per input supercell, not eV/atom.

The compositional edge features include first- and second-neighbor
metal Warren–Cowley parameters.

### Training

From `SRO/NCGNN/`:

```bash
python split_json.py

mkdir -p runs/TiZrHfNbTa

python main_new.py \
    --train_data TiZrHfNbTa_train.json \
    --val_data TiZrHfNbTa_val.json \
    --embedding onehot-embedding.json \
    --savepath runs/TiZrHfNbTa/ \
    --epochs 1000
```

Create the output directory before running. The trailing slash in `--savepath`
is required by the current filename construction.

The supplied splitter uses 80% training and 20% validation. For 1,050
configurations, its third output file named `test` is empty.

Validation MAE is used to select the best checkpoint. This validation set
should not be described as a fully independent final test.

### Prediction

```bash
python predict.py \
    --test_data TiZrHfNbTa_val.json \
    --embedding onehot-embedding.json \
    --modelpath runs/TiZrHfNbTa/best.pth.tar \
    --savepath runs/TiZrHfNbTa/validation_predictions.xlsx
```

The `--test_data` option is the prediction program's input argument name.
The command above evaluates the validation partition.

Prediction architecture options and elemental embeddings must match those
used to train the checkpoint.

The original training script exports predictions from the final-epoch
in-memory model, which may differ from the selected best checkpoint.
Use the prediction command above to evaluate the selected checkpoint explicitly.

### Extracting a small demonstration dataset

For a large graph JSON file, a small real subset can be extracted without
loading the entire file into memory:

```bash
python -m pip install ijson

python tools/extract_sro_demo.py \
    --input TiZrHfNbTa.json \
    --count 2 \
    --output sro_demo.json.gz
```

This preserves complete graph records and writes their configuration IDs
to a manifest.

Decompress the output before using the current JSON dataset loader.
The extracted subset is a software demonstration, not an independently
held-out evaluation set.

## NCGNN-assisted MMC

### Required inputs

Each temperature directory requires:

```text
POSCAR
best.pth.tar
onehot-embedding.json
```

The energy checkpoint must include the model state, target normalization,
and architecture arguments.

The supplied MMC input structures contain 216 atoms. Their metal counts
approximate the equimolar composition in a cell with 108 metal sites.

A model trained for one fixed supercell size should not be applied to a
different cell size without an appropriate validation or energy formulation.

### Running MMC

For example:

```bash
cd SRO/NCGNN_MC/2800

mkdir -p sro_structure

python mmc_carbide.py
```

The original program performs 10,000 trial swaps at the temperature specified
at the end of the script.

It writes:

- `mmc_log.txt`
- `sro.xlsx`
- `CONTCAR_out.vasp`
- Periodically saved structures in `sro_structure/`

Use a separate working copy to preserve the archived results.

The corresponding programs for 2000 and 3600 K are located in their
respective directories.

### Algorithm

At each MMC step:

1. Select two metal atoms of different species.
2. Generate a trial configuration by exchanging their positions.
3. Predict the current and trial configurational energies.
4. Accept energy-lowering exchanges.
5. Accept energy-increasing exchanges with probability
   `exp(-ΔE / (k_B T))`.
6. Record the energy and first-neighbor metal Warren–Cowley parameters.

MMC steps represent trial exchanges, not elapsed physical time.

The NCGNN compositional features use two neighbor shells, whereas the
distributed MMC SRO workbooks report first-neighbor parameters.

### Archived runtimes

The archived logs record:

| Temperature | Number of trial swaps | Elapsed time |
|---|---:|---:|
| 2000 K | 10,000 | 83,201.25 s |
| 2800 K | 10,000 | 64,945.02 s |
| 3600 K | 10,000 | 65,634.33 s |

These values are historical log records. The original hardware and
software environment still require confirmation.

## Reproducibility documentation

Additional documentation is provided in:

- [Algorithm descriptions](docs/ALGORITHMS.md)
- [Model card](docs/MODEL_CARD.md)
- [Data and checkpoint inventory](docs/DATA_AVAILABILITY.md)
- [Software validation](docs/VALIDATION.md)
- [Reproducibility and checklist review](docs/REPRODUCIBILITY_REVIEW.md)

The relevant algorithmic information should also be included or cited in
the manuscript or Supplementary Information.

This repository does not currently include all experimental raw data and
processing workflows needed to reproduce every main-text and supplementary
figure. Its present contents therefore do not, by themselves, establish an
exemption from a separate Source Data file.

## Attribution

The NCGNN framework was proposed by:

Wang, Y. et al. Nested crystal graph neural networks for modeling chemically
complex materials. *Acta Materialia* **303**, 121725 (2026).

https://doi.org/10.1016/j.actamat.2025.121725

The adapted SRO implementation draws on:

- NCGNN: https://github.com/Yidingwyd/NCGNN
- NCGNN with compositional edge features: https://github.com/Yidingwyd/NCGNN_v2
- CGCNN: https://github.com/txie-93/cgcnn
- Roost: https://github.com/CompRhys/roost

Third-party attribution and licensing information is documented in
[THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## License

A repository-wide license has not yet been selected for the authors'
original contributions.

Applicable third-party copyright and license notices must be retained.
The repository should not be described as MIT-licensed until the applicable
terms have been confirmed and a corresponding LICENSE file has been added.

Dataset licensing should be specified separately in the persistent data archive.
