# Weihe–Huaxian transfer validation

This directory is the fourth executable workflow in the repository. It is not
a fourth HBV model: it dynamically imports the frozen M0, M1, and M2
implementations, loads their trained states, and evaluates zero-shot transfer
to the Weihe basin at Huaxian.

## Source files

- `src/weihe_transfer_validate_oneclick_vscode.py`: prepares Weihe inputs and
  provides the reusable transfer helpers.
- `src/weihe_transfer_m0_m1_m2_direct.py`: applies all three model states and
  writes metrics and process diagnostics.
- `src/make_weihe_m0_m1_m2_transfer_pub_figure.py`: regenerates the paper
  transfer figure from the full local snapshot.

The scripts now resolve repository-relative model and checkpoint paths. Input
data paths are supplied through `.env.example` variables. New runtime outputs
are written under `runs/weihe_transfer/` by default.

The local `analysis/`, `outputs/`, logs, caches, prepared inputs, model states,
and generated figures are ignored. They contain data, numerical artifacts, or
old machine paths and are outside the code-only GitHub release.
