# Weihe–Huaxian transfer validation

This directory is the fourth executable workflow in the repository. It is not
a fourth HBV model: it dynamically imports the frozen M0, M1, and M2
implementations, loads their trained states, and evaluates zero-shot transfer
to the Weihe basin at Huaxian.

## Source files

- `prepare_inputs.py`: prepares Weihe inputs and
  provides the reusable transfer helpers.
- `run_transfer.py`: applies all three model states and
  writes metrics and process diagnostics.
- `plot_results.py`: regenerates the paper
  transfer figure from the full local snapshot.

The scripts now resolve repository-relative model and checkpoint paths. Input
data paths are supplied through `.env.example` variables. New runtime outputs
are written under `runs/weihe_m0_m1_m2_transfer/` by default.

```powershell
python .\workflows\weihe_m0_m1_m2_transfer\run_transfer.py
python .\workflows\weihe_m0_m1_m2_transfer\plot_results.py
```

The local run directory, logs, caches, prepared inputs, model states, numerical
outputs, and generated figures are ignored and remain outside the code-only
GitHub release.
