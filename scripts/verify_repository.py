#!/usr/bin/env python
"""Fast, dependency-free validation for the HESS release candidate."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PYTHON_FILES = [
    ROOT / "models" / "yangtze_m0_static_lucc" / "model.py",
    ROOT / "models" / "yangtze_m1_dynamic_lucc" / "model.py",
    ROOT / "models" / "yangtze_m2_dynamic_lucc_gdw" / "model.py",
    ROOT / "workflows" / "weihe_m0_m1_m2_transfer" / "prepare_inputs.py",
    ROOT / "workflows" / "weihe_m0_m1_m2_transfer" / "run_transfer.py",
    ROOT / "workflows" / "weihe_m0_m1_m2_transfer" / "plot_results.py",
]

POWERSHELL_FILES = [
    ROOT / "models" / "yangtze_m0_static_lucc" / "run.ps1",
    ROOT / "models" / "yangtze_m1_dynamic_lucc" / "run.ps1",
    ROOT / "models" / "yangtze_m2_dynamic_lucc_gdw" / "run.ps1",
    ROOT / "scripts" / "import_env.ps1",
]

REQUIRED_FILES = [
    ROOT / "README.md",
    ROOT / "LICENSE",
    ROOT / "DATA_LICENSE.md",
    ROOT / "CITATION.cff",
    ROOT / "environment.yml",
    ROOT / "docs" / "DATA_SOURCES.md",
    ROOT / "docs" / "REPRODUCIBILITY.md",
    ROOT / "docs" / "CODE_AND_DATA_AVAILABILITY.md",
]

MODEL_LAYOUT = [
    ("yangtze_m0_static_lucc", "M0"),
    ("yangtze_m1_dynamic_lucc", "M1"),
    ("yangtze_m2_dynamic_lucc_gdw", "M2"),
]


class Validation:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []
        self.passed = 0

    def ok(self, message: str) -> None:
        self.passed += 1
        print(f"[OK] {message}")

    def fail(self, message: str) -> None:
        self.failures.append(message)
        print(f"[FAIL] {message}")

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"[WARN] {message}")


def verify_required(v: Validation) -> None:
    for path in PYTHON_FILES + POWERSHELL_FILES + REQUIRED_FILES:
        if path.is_file() and path.stat().st_size > 0:
            v.ok(f"required file: {path.relative_to(ROOT)}")
        else:
            v.fail(f"missing or empty: {path.relative_to(ROOT)}")


def verify_python(v: Validation) -> None:
    for path in PYTHON_FILES:
        try:
            source = path.read_text(encoding="utf-8-sig")
            ast.parse(source, filename=str(path))
        except Exception as exc:  # pragma: no cover - diagnostic path
            v.fail(f"Python parse error in {path.relative_to(ROOT)}: {exc}")
        else:
            v.ok(f"Python AST: {path.relative_to(ROOT)}")


def verify_path_contracts(v: Validation) -> None:
    for slug, model_key in MODEL_LAYOUT:
        model_path = ROOT / "models" / slug / "model.py"
        launcher_path = ROOT / "models" / slug / "run.ps1"
        model_source = model_path.read_text(encoding="utf-8-sig")
        launcher_source = launcher_path.read_text(encoding="utf-8-sig")
        required_launcher_tokens = [
            "Join-Path $PSScriptRoot '..\\..'",
            "Join-Path $PSScriptRoot 'model.py'",
            f"-Filter '{slug}_*'",
            f'"{slug}_$timestamp"',
        ]
        missing = [token for token in required_launcher_tokens if token not in launcher_source]
        if missing:
            v.fail(f"{model_key} launcher path contract missing: {', '.join(missing)}")
        elif f' / "runs" / "{slug}"' not in model_source:
            v.fail(f"{model_key} model default output does not use {slug}")
        else:
            v.ok(f"{model_key} path contract: {slug}")

    runner = (ROOT / "workflows" / "weihe_m0_m1_m2_transfer" / "run_transfer.py").read_text(
        encoding="utf-8-sig"
    )
    workflow_tokens = [
        'WORKFLOW_SLUG = "weihe_m0_m1_m2_transfer"',
        '"target_slug": "weihe_m0_static_lucc"',
        '"target_slug": "weihe_m1_dynamic_lucc"',
        '"target_slug": "weihe_m2_dynamic_lucc_gdw"',
    ]
    missing = [token for token in workflow_tokens if token not in runner]
    if missing:
        v.fail(f"transfer path contract missing: {', '.join(missing)}")
    else:
        v.ok("transfer path contract: weihe_m0_m1_m2_transfer")


def verify_metadata(v: Validation, release_mode: bool) -> None:
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for token in ("cff-version: 1.2.0", "version: \"1.0.0\"", "license: MIT", "family-names: Zhou"):
        if token in cff:
            v.ok(f"CITATION.cff field: {token}")
        else:
            v.fail(f"CITATION.cff missing field: {token}")

    statement = (ROOT / "docs" / "CODE_AND_DATA_AVAILABILITY.md").read_text(encoding="utf-8")
    placeholders = ["[VERSION-SPECIFIC ZENODO DOI]", "[PROVIDER AND ACCESS ROUTE]"]
    remaining = [item for item in placeholders if item in statement]
    if remaining and release_mode:
        v.fail(f"release placeholders remain: {', '.join(remaining)}")
    elif remaining:
        v.warn(f"pre-release placeholders remain: {', '.join(remaining)}")
    else:
        v.ok("HESS availability placeholders resolved")


def verify_tracked_paths(v: Validation) -> None:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        v.warn("Git tracked-file scan skipped (repository not initialized yet)")
        return

    tracked = [ROOT / line for line in result.stdout.splitlines() if line]
    forbidden_scope = {"checkpoints", "results"}
    forbidden_suffixes = {".pt", ".pth", ".ckpt", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pdf"}
    scope_offenders = [
        str(path.relative_to(ROOT))
        for path in tracked
        if path.relative_to(ROOT).parts[0] in forbidden_scope
        or path.suffix.lower() in forbidden_suffixes
    ]
    if scope_offenders:
        v.fail(f"non-code publication artifacts in Git candidate: {', '.join(scope_offenders)}")
    else:
        v.ok(f"code-only Git scope ({len(tracked)} candidate files)")

    forbidden = ("C:" + "\\Users\\terry", "D:" + "\\VS_Code", "D:" + "/VS_Code")
    text_suffixes = {".py", ".ps1", ".md", ".json", ".yml", ".yaml", ".txt", ".cff", ".csv"}
    offenders = []
    for path in tracked:
        if path.suffix.lower() not in text_suffixes or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8-sig", errors="replace")
        if any(pattern in content for pattern in forbidden):
            offenders.append(str(path.relative_to(ROOT)))
    if offenders:
        v.fail(f"tracked machine-specific paths: {', '.join(offenders)}")
    else:
        v.ok(f"tracked path scan ({len(tracked)} files)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release",
        action="store_true",
        help="also fail on unresolved DOI/provider placeholders",
    )
    args = parser.parse_args()

    validation = Validation()
    verify_required(validation)
    verify_python(validation)
    verify_path_contracts(validation)
    verify_metadata(validation, release_mode=args.release)
    verify_tracked_paths(validation)

    print(
        f"\nSummary: {validation.passed} passed, "
        f"{len(validation.warnings)} warnings, {len(validation.failures)} failures"
    )
    if validation.failures:
        for failure in validation.failures:
            print(f" - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
