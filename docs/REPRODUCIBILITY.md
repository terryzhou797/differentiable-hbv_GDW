# Reproducibility guide

## Experiment periods

The Yangtze experiments use 1980-01-01 to 2018-12-31, with 1980 as model
warm-up, 1981-2010 for calibration, 2011-2012 for validation, and 2013-2018
for testing. The Weihe zero-shot transfer uses 1980-01-01 to 2009-12-31, with
1980 as warm-up and 1981-2009 as the main evaluation period.

## Code-only release

The three frozen Python implementations expose the model equations,
parameter-learning architectures, training loops, evaluation metrics, and
output logic. The transfer directory exposes its preprocessing, state-loading,
simulation, diagnostics, and plotting workflow. No weights, data, results, or
figures are distributed in Git.

## Reproduction levels

1. **Code verification** uses only the Python standard library and checks all
   Python syntax, required metadata, and the code-only Git scope.
2. **Weihe transfer rerun** requires the three trained model states plus Weihe
   CMFD, GLEAM PET, static attributes, routing, dynamic CLCD, subbasin
   geometry, and observed discharge.
3. **Full model recalibration** additionally requires the three Yangtze basin
   forcing, streamflow, land-cover, soil, terrain, NDVI, routing, and GDW
   inputs listed in `.env.example`.

Because levels 2 and 3 depend on artifacts outside this repository, the code
release alone supports method inspection and execution once users obtain the
documented inputs; it does not claim a self-contained numerical reproduction.

## Determinism

The scripts set a fixed default random seed (`20260424`). GPU execution can
still vary because the code permits automatic CUDA selection and TF32 and does
not force every PyTorch deterministic algorithm. The intended standard is
tolerance-based metric reproduction, not bit-for-bit equality across hardware
and CUDA/cuDNN versions. Use `DEVICE_MODE=cpu` for the most portable smoke
check.

## Validation command

```powershell
python .\scripts\verify_repository.py
```

Local authors who retain the ignored full transfer snapshot can also run the
plotting script, but its generated figures must remain outside Git.
