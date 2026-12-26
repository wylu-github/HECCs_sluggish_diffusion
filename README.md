# Sluggish Diffusion in High-Entropy Carbide Ceramics

This repository contains the machine-learning models, kinetic Monte Carlo (kMC) simulations, and chemical short-range-order (SRO) calculations used in:

**“Unveiling the existence and origin of sluggish diffusion in high-entropy ceramics”**

The code supports three main workflows:

- Training and evaluating neural-network models for vacancy-mediated migration barriers.
- Performing machine-learning-assisted kMC simulations of metallic and carbon diffusion.
- Training a nested crystal graph neural network (NCGNN) and coupling it with Metropolis Monte Carlo (MMC) simulations to investigate chemical SRO.

## 1. Repository contents

| Directory or file | Description |
| --- | --- |
| `ML/model_VZr/` | Migration-barrier model for M–VM exchanges |
| `ML/model_VZr_VC/` | Migration-barrier model for M–VMC exchanges |
| `ML/model_VC/` | Migration-barrier model for C–VC exchanges |
| `kMC/model/` | kMC implementation, feature construction, trained migration-barrier models, and reference structure |
| `kMC/code/` | Batch drivers for diffusion simulations |
| `kMC/results/` | Archived simulation results |
| `SRO/NCGNN/` | NCGNN training and energy-prediction code |
| `SRO/NCGNN_MC/2000/` | MMC calculations at 2000 K |
| `SRO/NCGNN_MC/2800/` | MMC calculations at 2800 K |
| `SRO/NCGNN_MC/3600/` | MMC calculations at 3600 K |
| `examples/` | Migration-barrier prediction and short kMC examples |
| `requirements-core.txt` | Dependencies for migration-barrier models and kMC |
| `requirements-sro.txt` | Dependencies for NCGNN and MMC |
| `LICENSE` | License for original contributions |
| `THIRD_PARTY_NOTICES.md` | Third-party code acknowledgements and licensing information |

### Migration-mechanism notation

| Code label | Physical mechanism |
| --- | --- |
| `VZr` | M–VM: metallic atom exchange with a metal vacancy |
| `VZr_VC` | M–VMC: metallic atom exchange with a metal–carbon divacancy |
| `VC` | C–VC: carbon atom exchange with a carbon vacancy |

`VZr` is a legacy identifier used in filenames and does not restrict the migrating metallic species to Zr.

## 2. System requirements and installation

Two separate Python environments are used. Install the migration-barrier/kMC and SRO dependencies in separate environments.

### 2.1 Download the repository

```bash
git clone https://github.com/wylu-github/HECCs_sluggish_diffusion.git
cd HECCs_sluggish_diffusion
```

### 2.2 Migration-barrier and kMC environment

The research environment used:

- Linux, x86_64; kernel version `6.8.0-149-generic`
- Python 3.8.20
- PyTorch 2.0.0, CUDA 11.7 build
- NumPy 1.24.3
- SciPy 1.10.1
- pandas 2.0.3
- scikit-learn 1.3.2
- joblib 1.4.2
- Matplotlib 3.7.2
- openpyxl 3.1.5
- ASE 3.23.0
- DScribe 2.1.1

An NVIDIA RTX A6000 was available in this environment. The supplied migration-barrier prediction and kMC examples can run on a CPU.

Using Conda:

```bash
conda create -n hecc-kmc python=3.8.20 -y
conda activate hecc-kmc

python -m pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements-core.txt
```

### 2.3 SRO environment

The SRO environment used:

- Python 3.9.25
- PyTorch 2.5.1
- torch-scatter 2.1.2+pt25cu121
- pymatgen 2024.8.9
- NumPy 1.26.4
- SciPy 1.13.1
- pandas 2.3.3
- scikit-learn 1.6.1
- ASE 3.23.0
- openpyxl 3.1.5
- tqdm 4.67.1

Install this environment separately:

```bash
conda create -n hecc-sro python=3.9.25 -y
conda activate hecc-sro

python -m pip install -r requirements-sro.txt
```

The SRO requirements file specifies the CUDA 12.1 PyTorch build and the corresponding torch-scatter wheel source. These builds must remain compatible.

Installation time depends on network speed and the availability of precompiled packages. Installation time on a standard desktop computer has not been benchmarked.

## 3. Quick-start examples

Run the following examples from the repository root using the `hecc-kmc` environment.

### 3.1 Migration-barrier prediction

```bash
conda activate hecc-kmc
python examples/predict_barriers.py
```

This example loads the three trained migration-barrier models and predicts barriers for the first ten configurations in each corresponding feature workbook.

It generates:

- `examples/generated/barrier_predictions.csv`
- `examples/generated/barrier_predictions.summary.json`

The CSV contains the model identifier, configuration identifier, DFT barrier, and predicted barrier, with energies in eV.

A reference output is available at:

[examples/barrier_predictions.csv](examples/barrier_predictions.csv)

This example checks model loading, preprocessing, and prediction. It uses existing dataset entries and is not an independent evaluation dataset.

### 3.2 Short kMC simulations

```bash
python examples/run_kmc_demo.py
```

The example performs separate metallic and carbon diffusion simulations for `(TiZrHf)C` at 2800 K, using 100 accepted jumps per simulation.

Outputs are written to:

```text
examples/generated/kmc_demo/
```

They include:

- `kmc_metal.xlsx`
- `kmc_carbon.xlsx`
- Result checkpoint files
- `metal_demo.log`
- `carbon_demo.log`
- `summary.json`

A reference summary is available at:

[examples/kmc_demo_summary.json](examples/kmc_demo_summary.json)

To change the number of jumps:

```bash
python examples/run_kmc_demo.py --steps 1000
```

The default example is intended to verify execution and output generation. Diffusivities from 100 jumps should not be treated as converged production results.

In an additional CPU verification environment using Python 3.12.16 and PyTorch 2.6.0, the metallic and carbon examples took approximately 5 s and 8 s, respectively, including subprocess startup. These timings are indicative and depend on the computer and software environment.

## 4. Migration-barrier models

Each directory under `ML/` contains the feature workbook, neural-network implementation, training scripts, and saved model files.

The principal files are:

| File | Purpose |
| --- | --- |
| `features.xlsx` | Configuration identifiers, input features, and DFT migration barriers |
| `migration_energy_nn.py` | Neural-network definition |
| `hyperparameter_tuning.py` | Hyperparameter selection |
| `train_and_evaluate.py` | Model training and evaluation |
| `best_params_*.pkl` | Saved hyperparameters |
| `scaler_*.pkl` | Saved feature scaler |
| `final_*_model.pth` | Trained model weights |
| `model_predictions.xlsx` | Exported predictions |

In each feature workbook, the first column contains configuration identifiers, the intermediate columns contain input features, and the final column contains the DFT migration barrier in eV.

### 4.1 Training

For example:

```bash
cd ML/model_VZr
python hyperparameter_tuning.py
python train_and_evaluate.py
```

The same procedure applies in `ML/model_VZr_VC/` and `ML/model_VC/`.

For a new fit, the scripts reserve the same fixed 20% row holdout before
hyperparameter tuning or scaling. The grid search uses five folds within the
remaining 80%, with a scaler fitted separately on each fold's training rows.
Final training saves a scaler fitted on the 80% training split alongside its
weights. This row-level holdout measures performance on held-out configurations
from the supplied tables. Generalization to unseen compositions requires a
composition-disjoint evaluation.

The distributed weights, scalers and archived predictions come from the
historical workflow, which fitted the scaler before partitioning and included
the full table in hyperparameter tuning. Treat the archived metrics as
historical diagnostics. The new training protocol can produce different weights
and metrics. The distributed migration-barrier models apply two affine layers
in sequence, without a hidden activation in these checkpoints.

Training and tuning can overwrite saved models, scalers, and prediction files. Use a separate working copy when retaining the archived results.

### 4.2 Prediction on new data

New feature arrays must follow the same feature definitions and column order as the corresponding training workbook.

For each mechanism:

1. Construct the required features.
2. Apply the saved scaler for that mechanism.
3. Load the matching network parameters and weights.
4. Predict the migration barrier in eV.

Scalers and model files from different mechanisms must not be interchanged.

## 5. kMC simulations

The following commands are run from the repository root using the `hecc-kmc` environment.
All drivers default to the four equiatomic metal sublattices in (TiZrHf)C,
(TiZrHfNb)C, (TiZrHfNbTa)C, and (HfNbTa)C. Use `--systems` to select a subset.

### 5.1 Temperature-dependent metallic diffusion

`V_Me` starts with one metal vacancy and a fully occupied carbon sublattice.

```bash
python kMC/code/run_vme_all_systems_temperatures.py \
  --workdir kMC/model \
  --temperatures 2000,2400,2800,3200,3600 \
  --steps 100000 \
  --workers 1 \
  --output metallic_diffusion.xlsx
```

### 5.2 Temperature-dependent carbon diffusion

`V_C` starts with one carbon vacancy and a fully occupied metal sublattice.

```bash
python kMC/code/run_vc_all_systems_temperatures.py \
  --workdir kMC/model \
  --temperatures 2000,2400,2800,3200,3600 \
  --steps 100000 \
  --workers 1 \
  --output carbon_diffusion.xlsx
```

The `--workdir kMC/model` argument identifies the directory containing the model files and reference structure.

### 5.3 Metallic diffusion with carbon vacancies

The `V_Me_C` temperature series uses one metal vacancy and 100 fixed carbon
vacancies (2.5% of the 4000 carbon sites).

```bash
python kMC/code/run_vme_all_systems_temperatures.py \
  --workdir kMC/model \
  --carbon-vacancies 100 \
  --output metallic_diffusion_with_carbon_vacancies.xlsx
```

For the concentration series at 2800 K, run:

```bash
python kMC/code/run_vme_all_systems_carbon_content.py \
  --workdir kMC/model \
  --steps 100000 \
  --workers 1 \
  --output metallic_diffusion_carbon_vacancies.xlsx
```

The supplied concentration-series driver uses 2800 K and introduces 100–600 carbon vacancies into a reference carbon sublattice containing 4000 sites.
The supplied ZrC cell is a lattice template. The drivers assign the metal
occupations and vacancy positions from seeded random draws. Comparisons with
historical runs using other atomic arrangements or seeds can therefore differ.

### 5.4 Algorithm and outputs

For each kMC event:

1. Identify candidate atom–vacancy exchanges.
2. Construct the local features and predict the migration barriers.
3. Calculate transition rates as `r = ν exp[−Em/(kB T)]`.
4. Select an event with probability proportional to its rate.
5. Advance time by `Δt = −ln(u)/Σr`, where `u` is uniformly distributed between zero and one.
6. Update atomic positions and accumulated diffusion statistics.

Each workbook contains a `Summary` sheet and one sheet per selected composition.
On the composition sheets, `Folder` is the temperature in kelvin for a
temperature sweep or the number of carbon vacancies for a concentration sweep.
`Total time` is simulated time in seconds. The summary includes the accepted
jump count and the random seeds. The attempt frequencies in the supplied
implementation are 1.039 × 10¹³ s⁻¹ for metal hops and 3.926 × 10¹³ s⁻¹ for
carbon hops.

Tracer diffusivities are calculated from the accumulated mean-square displacements using `D = MSD/(6t)`, with conversion from Å²/s to m²/s.

The supplied reference cell contains 8000 atoms before vacancy introduction, comprising 4000 metallic sites and 4000 carbon sites. Several geometric and normalization settings are specific to this reference cell. Changing the cell size requires consistent updates to these settings.

Batch checkpoint files store completed calculation results. They do not provide a complete restart of an individual atomic trajectory. Use a new output filename when changing simulation settings.

The four workbooks under `kMC/results/` consolidate the historical reference
tables for TiZrHf, TiZrHfNb, TiZrHfNbTa, and HfNbTa. They cover the `V_Me`
and `V_C` temperature sweeps, the `V_Me_C` temperature sweep with 100 carbon
vacancies, and the `V_Me_C` concentration sweep at 2800 K. Missing values are
preserved. In the TiZrHfNb `V_Me_C` temperature table, the 2800 K diffusivity
and correlation factor are blank, and the reported jump frequency is
inconsistent with the corresponding 100-vacancy concentration-table entry.
Treat this temperature-table row as unverified. Files named
`*.simulation-checkpoint.json` and the run logs document separate batch
simulations. Save new runs to a separate output path.
The quick-start runs verify execution. To assess numerical agreement with a
historical result, match the full starting structure, vacancy configuration,
temperature and jump count, and compare the diffusivity, jump frequency and
correlation factor across multiple seeds where possible.

## 6. SRO data and trained NCGNN checkpoint

The SRO configuration data and trained NCGNN checkpoint are available through two version-specific Zenodo records:

| Record | Files | Use |
| --- | --- | --- |
| [Configuration-data release](https://doi.org/10.5281/zenodo.25128841) | `TiZrHfNbTa_train.json`, `TiZrHfNbTa_val.json`, and `TiZrHfNbTa_test.json` | Training and validation of the configurational-energy model |
| [Checkpoint release](https://doi.org/10.5281/zenodo.25127306) | `best.pth.tar` and `TiZrHfNbTa_train.json` | Trained NCGNN checkpoint and startup reference data for MMC |

Both records are titled **DFT Training Data and NCGNN Model for Chemical Short-Range Order in (TiZrHfNbTa)C**. Use the specific links above because the two versions contain different files.

### 6.1 Files for NCGNN training and prediction

Download the training and validation JSON files from the configuration-data release and place them in `SRO/NCGNN/`.

The deposited `TiZrHfNbTa_test.json` contains an empty JSON object (`{}`). It does not provide an independent test dataset and must not be used as input to the prediction script.

The validation file can be used to evaluate a compatible checkpoint, with the outputs identified as validation predictions.

### 6.2 Files for MMC

Download `best.pth.tar` and its accompanying `TiZrHfNbTa_train.json` from the checkpoint release.

Each temperature directory under `SRO/NCGNN_MC/` requires access to:

- `best.pth.tar`
- `TiZrHfNbTa_train.json`
- `onehot-embedding.json`
- `POSCAR`

The MMC driver first looks for `TiZrHfNbTa_train.json` beside the checkpoint
and falls back to the training-data path recorded in the checkpoint. It reads a
reference configuration to determine the model's input feature dimensions.

## 7. NCGNN training and energy prediction

From the repository root, activate the SRO environment and enter the NCGNN directory:

```bash
conda activate hecc-sro
cd SRO/NCGNN
```

### 7.1 Data format

The NCGNN dataset contains crystal-structure information, chemical descriptors, and DFT total energies.

The model combines:

- A structural graph describing crystallographic sites and interatomic distances.
- Compositional graphs incorporating first- and second-neighbor Warren–Cowley parameters.

The prediction target is the DFT total energy in eV per input supercell.

### 7.2 Training

After placing the training and validation JSON files in this directory:

```bash
mkdir -p runs/TiZrHfNbTa

python main_new.py \
  --train_data TiZrHfNbTa_train.json \
  --val_data TiZrHfNbTa_val.json \
  --embedding onehot-embedding.json \
  --savepath runs/TiZrHfNbTa/ \
  --epochs 1000
```

The output directory must exist. Retain the trailing slash in `--savepath`.

The training procedure uses the validation MAE to select the best checkpoint. A dataset used for checkpoint selection is a validation set and should be distinguished from an independent test set.

The optional `split_json.py` script partitions a complete JSON dataset. Its current default ratios allocate 80% to training and 20% to validation, leaving the test subset empty. Adjust the splitting procedure if an additional independent test set is required.

### 7.3 Energy prediction

To evaluate the downloaded checkpoint, place `best.pth.tar` in `SRO/NCGNN/` and use the non-empty validation dataset:

```bash
python predict.py \
  --test_data TiZrHfNbTa_val.json \
  --embedding onehot-embedding.json \
  --modelpath best.pth.tar \
  --savepath validation_predictions.xlsx
```

The network architecture settings must match those used to generate the checkpoint.

To evaluate a newly trained checkpoint, replace `--modelpath` with its corresponding path, for example:

```bash
python predict.py \
  --test_data TiZrHfNbTa_val.json \
  --embedding onehot-embedding.json \
  --modelpath runs/TiZrHfNbTa/best.pth.tar \
  --savepath validation_predictions.xlsx
```

The `--test_data` argument specifies the input dataset; its name does not make the supplied data an independent test set.

Predictions obtained from `TiZrHfNbTa_val.json` must be identified as validation predictions. Do not use the empty deposited test JSON for these commands.

## 8. NCGNN-assisted MMC simulations

Separate calculation directories are provided for 2000, 2800, and 3600 K.

After placing the required checkpoint and JSON file in the corresponding temperature directory, run the calculation from that directory.

For example, from the repository root:

```bash
conda activate hecc-sro
cd SRO/NCGNN_MC/2000

mkdir -p sro_structure
python mmc_carbide.py
```

Repeat the procedure in the `2800/` and `3600/` directories for the other temperatures.

### 8.1 Algorithm

At each MMC step:

1. Randomly select two metallic atoms of different species.
2. Exchange their positions while retaining the overall composition and carbon-sublattice occupancy.
3. Predict the total energy of the trial configuration using the trained NCGNN.
4. Calculate `ΔE = Etrial − Ecurrent`.
5. Accept the exchange if `ΔE ≤ 0`; otherwise, accept it with probability `exp[−ΔE/(kB T)]`.
6. Record the energy and Warren–Cowley SRO parameters.

MMC steps represent configurational sampling. The per-step time in the log
measures wall-clock execution time.

The supplied MMC input structures contain 216 atoms. Applying the energy model to a different supercell size requires separate validation.

### 8.2 Outputs and computational time

The calculation generates:

- `mmc_log.txt`
- `sro.xlsx`
- `CONTCAR_out.vasp`
- Periodically saved structures in `sro_structure/`

The supplied scripts perform 10,000 trial exchanges. Running them can overwrite existing results; use separate working copies to retain archived calculations.

Archived logs record approximately 18–23 h for the complete MMC runs. These are historical run times, and the hardware configuration for those runs has not been independently documented. They should not be interpreted as desktop benchmarks.

## 9. Reproducibility

For reproducible calculations, retain:

- The code version or Git commit.
- Python and package versions.
- Input structures and dataset versions.
- Model weights, scalers, and hyperparameters.
- Random seeds.
- Temperatures, vacancy concentrations, and simulation lengths.

The supplied examples verify model loading, prediction, and short kMC execution.

Reproducing the complete manuscript calculations requires the corresponding production inputs, model files, and simulation settings.

Small numerical differences may arise across software versions or hardware. Short stochastic trajectories can also differ because of numerical changes affecting event selection.

## 10. License and third-party code

Original contributions are distributed under the MIT License:

[LICENSE](LICENSE)

Third-party components remain subject to their original licensing terms. Attribution and additional information are provided in:

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

The NCGNN implementation builds on the framework developed by Wang and colleagues. Please also cite the original methodological work when using the SRO workflow.

## 11. Citation

If you use this repository, please cite the associated manuscript and the relevant underlying methods.

For the deposited SRO files, cite the specific Zenodo version used:

- **Configuration data:** Lu, Wenyu. *DFT Training Data and NCGNN Model for Chemical Short-Range Order in (TiZrHfNbTa)C*. Zenodo. https://doi.org/10.5281/zenodo.25128841
- **Trained NCGNN checkpoint and accompanying startup data:** Lu, Wenyu. *DFT Training Data and NCGNN Model for Chemical Short-Range Order in (TiZrHfNbTa)C*. Zenodo. https://doi.org/10.5281/zenodo.25127306

Cite both records when using files from both versions.

The final publication reference will be added when available.

## 12. Questions

Please use the repository's GitHub Issues page for questions about installation, input formats, or code execution:

https://github.com/wylu-github/HECCs_sluggish_diffusion/issues
