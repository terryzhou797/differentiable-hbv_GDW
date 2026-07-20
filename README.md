# Differentiable HBV with dynamic LUCC and reservoir constraints

Source-code repository accompanying the manuscript:

> Zhou, T. et al. (2026), *Integration dynamic LUCC and reservoir constrain
> schemes into differentiable modelling: Can we narrow the hydrologic
> knowledge gap in the big data era?*

This code-only release contains the frozen implementations of three
differentiable HBV configurations and the Weihe-Huaxian zero-shot transfer
workflow. It intentionally excludes manuscript figures, model checkpoints,
observations, forcing data, processed data, and numerical results.

## Model configurations

| ID | Configuration | Frozen implementation | Launcher |
|---|---|---|---|
| M0 | Static LUCC baseline; LSTM-HBV-DAG-Muskingum-Cunge routing | `M0/yangtze_tribasin_lstm_hbv_dag_mcrouting_calibrate_hesssafe.py` | `M0/run_yangtze_tribasin_lstm_hbv_dag_mcrouting_checkpoint_background_hesssafe.ps1` |
| M1 | Attribute-conditioned regionalized dHBV with annual dynamic LUCC | `M1/yangtze_tribasin_trg_dhbv_dag_dynamic_lucc.py` | `M1/run_yangtze_tribasin_trg_dhbv_dag_dynamic_lucc.ps1` |
| M2 | M1 plus Global Dam Watch reservoir constraints | `M2/yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.py` | `M2/run_yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.ps1` |

The fourth source-code group is a **transfer-validation workflow**, not a
fourth HBV model. It applies M0-M2 to the Weihe basin without target-domain
calibration; see `transfer_validation/`.

## Repository layout

```text
M0/, M1/, M2/             Frozen model implementations and launchers
transfer_validation/src/  Weihe input preparation, transfer, and plotting code
docs/                     Data provenance, reproducibility, and HESS statement
scripts/                  Environment loader and code verifier
```

## Quick start

### 1. Create the software environment

```powershell
conda env create -f environment.yml
conda activate diff-hbv-hess
```

The recorded working environment was Python 3.13.13, PyTorch 2.6.0+cu124,
NumPy 2.4.6, Pandas 3.0.2, Matplotlib 3.10.9, GeoPandas 1.1.3, Shapely 2.1.2,
and PyProj 3.7.2.

### 2. Configure external inputs

Copy `.env.example` to `.env`, replace the example paths, and load it into the
current PowerShell process:

```powershell
Copy-Item .env.example .env
. .\scripts\import_env.ps1 -Path .env
```

The `.env.example` file is a complete path checklist; it is not loaded
automatically. Data sources and access constraints are documented in
`docs/DATA_SOURCES.md`.

### 3. Verify the code bundle

```powershell
python .\scripts\verify_repository.py
```

This checks all six Python files, required repository metadata, and the
code-only Git scope without running a calibration.

### 4. Run a configuration

The launchers resolve the repository root automatically and only accept the
exact publication model script, preventing fallback to an older architecture.

```powershell
$python = (Get-Command python).Source

& .\M0\run_yangtze_tribasin_lstm_hbv_dag_mcrouting_checkpoint_background_hesssafe.ps1 `
  -Action start -PythonExe $python

& .\M1\run_yangtze_tribasin_trg_dhbv_dag_dynamic_lucc.ps1 `
  -Action start -PythonExe $python

& .\M2\run_yangtze_tribasin_trg_dhbv_dag_lucc_gdw_reservoir_albers_v8.ps1 `
  -Action gdwcheck -PythonExe $python
```

After a successful M2 preflight, replace `gdwcheck` with `start`. Runtime
outputs are written below `runs/`, which is excluded from version control.

## Reproducibility boundary

The repository exposes the exact algorithms, launchers, environment, path
schema, preprocessing logic, evaluation logic, and plotting code. A numerical
rerun additionally requires provider-controlled inputs and the trained model
states, neither of which is uploaded to this code-only repository. See
`docs/REPRODUCIBILITY.md` for the precise boundary.

## Code and data availability

The manuscript-ready statement and remaining DOI/access placeholders are in
`docs/CODE_AND_DATA_AVAILABILITY.md`. The planned development repository is
`https://github.com/terryzhou797/differentiable-hbv-hess`. The paper should
cite the version-specific Zenodo DOI for release `v1.0.0`, not the mutable
`main` branch.

## Citation and license

Citation metadata are provided in `CITATION.cff`. Source code and
documentation are licensed under the MIT License. No data or numerical model
artifacts are distributed by this repository; see `DATA_LICENSE.md`.
