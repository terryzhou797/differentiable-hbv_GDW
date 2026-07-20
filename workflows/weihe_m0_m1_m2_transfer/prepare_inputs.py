#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Weihe input preparation and standalone M1 transfer validation.

This script runs the trained TRG-dHBV-DAG-MCRouting model on the Weihe basin
at Huaxian outlet (GRIDCODE=91), without command-line arguments and without
re-training. Put this file in VS Code and click Run Python File.

Main design
-----------
1. Prepare Weihe static attributes from the local workbook / CSV files.
2. Use CLCD and HWSD lookup workbooks to robustly standardize LUCC and SOIL fields.
3. Import the original TRG-dHBV-DAG model script and reuse its BasinConfig,
   build_forcing_pack, MultiBasinLSTMHBVModel, DAG routing and diagnostics.
4. Load the best trained state_dict and run a pure transfer simulation for 1980-2009.

Paths can be supplied through the environment variables documented in the
repository's ``.env.example`` file.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Runtime safety guards before numpy/pandas/torch import.
os.environ.setdefault("KMP_WARNINGS", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))
os.environ.setdefault("NUMEXPR_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))

import numpy as np
import pandas as pd
import torch


# =============================================================================
# CONFIG: edit here only. No command-line arguments are required.
# =============================================================================

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WEIHE_DATA_ROOT = Path(
    os.getenv("WEIHE_DATA_ROOT", str(REPOSITORY_ROOT / "data" / "raw" / "weihe"))
).expanduser()
DEFAULT_HELPER_RUN_ROOT = REPOSITORY_ROOT / "runs" / "weihe_m1_dynamic_lucc_transfer"


def env_path(name: str, default: Path) -> str:
    return str(Path(os.getenv(name, str(default))).expanduser())


@dataclass
class OneClickConfig:
    # Original model and trained checkpoint.
    model_script: str = env_path(
        "M1_MODEL_SCRIPT", REPOSITORY_ROOT / "models" / "yangtze_m1_dynamic_lucc" / "model.py"
    )
    best_state: str = env_path(
        "M1_CHECKPOINT",
        REPOSITORY_ROOT / "checkpoints" / "yangtze_m1_dynamic_lucc" / "best_model_state.pt",
    )

    # Weihe basin data root.
    weihe_root: str = env_path("WEIHE_DATA_ROOT", WEIHE_DATA_ROOT)
    gis_dir: str = env_path("WEIHE_GIS_DIR", WEIHE_DATA_ROOT / "GIS")
    sub_attr_xls: str = env_path("WEIHE_SUB_ATTR_XLS", WEIHE_DATA_ROOT / "sub_attributions.xls")

    # Soil and LUCC lookup workbooks.
    clcd_index_xlsx: str = env_path("CLCD_INDEX_XLSX", WEIHE_DATA_ROOT / "CLCD_classificationsystem.xlsx")
    hwsd_name_xlsx: str = env_path("HWSD_NAME_XLSX", WEIHE_DATA_ROOT / "HWSD_soil_names.xlsx")
    hwsd_smu_xlsx: str = env_path("HWSD_SMU_XLSX", WEIHE_DATA_ROOT / "HWSD2_SMU.xlsx")

    # Forcing and observation.
    cmfd: str = env_path("WEIHE_CMFD_PATH", WEIHE_DATA_ROOT / "meteo" / "CMFD_Weihe_meteo.csv")
    pet: str = env_path("WEIHE_GLEAM_PET_PATH", WEIHE_DATA_ROOT / "meteo" / "GLEAM_PET_weihe_subbasins.csv")
    qobs: str = env_path("WEIHE_QOBS_PATH", WEIHE_DATA_ROOT / "flow" / "weiheflow_5stations_1980_2009.csv")
    qobs_station: str = "huaxian"

    # Huaxian outlet.
    outlet_gridcode: int = 91
    outlet_name: str = "Huaxian"

    # Output.
    run_root: str = env_path("WEIHE_HELPER_RUN_ROOT", DEFAULT_HELPER_RUN_ROOT)
    out_dir: str = env_path("WEIHE_HELPER_OUT_DIR", DEFAULT_HELPER_RUN_ROOT / "outputs")

    # Dates. Qobs is 1980-2009; the model script uses env START/END.
    start_date: str = "1980-01-01"
    end_date: str = "2009-12-31"
    signature_start: str = "1981-01-01"
    signature_end: str = "2009-12-31"
    eval_warmup_days: int = 365
    local_warmup_days: int = 180

    # Runtime. Your laptop has RTX 4060, but CPU is often more stable for one-click validation.
    # Use "auto" if you want CUDA automatically; use "cpu" if ArcGIS/Python memory pressure is high.
    device: str = "auto"  # "auto", "cuda", or "cpu"
    allow_kmp_duplicate_runtime: bool = True
    force_strict_routing_off: bool = False
    max_gpu_memory_fraction: float = 0.65
    torch_threads: int = 8
    plots: bool = True

    # Sheet names in sub_attributions workbook.
    sheet_lucc: str = "sub_lucc"
    sheet_soil: str = "sub_soil"
    sheet_slope: str = "sub_slope"
    sheet_fa: str = "sub_fa"
    sheet_falog: str = "sub_falog"
    sheet_twi: str = "sub_twi"


CFG = OneClickConfig()


# =============================================================================
# Generic utilities
# =============================================================================

def norm_path(x: str | Path) -> str:
    return str(x).replace("\\", "/")


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)


def candidate_paths(*items: str | Path) -> List[Path]:
    out: List[Path] = []
    here = Path(__file__).resolve().parent
    data = Path("/mnt/data")
    for item in items:
        if not item:
            continue
        p = Path(str(item).replace("\\", "/"))
        out.append(p)
        out.append(here / p.name)
        out.append(data / p.name)
        # Uploaded-file fallback variants such as name(1).csv or name(2).pt.
        if p.suffix:
            for k in range(1, 8):
                out.append(here / f"{p.stem}({k}){p.suffix}")
                out.append(data / f"{p.stem}({k}){p.suffix}")
            # Some uploaded scripts have spaces before the numeric suffix.
            for k in range(1, 8):
                out.append(here / f"{p.stem} ({k}){p.suffix}")
                out.append(data / f"{p.stem} ({k}){p.suffix}")
    # preserve order and remove duplicates
    seen = set()
    uniq = []
    for p in out:
        s = str(p)
        if s not in seen:
            seen.add(s)
            uniq.append(p)
    return uniq


def find_first_existing(candidates: Sequence[str | Path], label: str) -> str:
    tried = []
    for c in candidates:
        if not c:
            continue
        p = Path(str(c).replace("\\", "/"))
        tried.append(str(p))
        if p.exists():
            return norm_path(p.resolve())
    raise FileNotFoundError(f"Cannot find {label}. Tried: {tried}")


def require_exists(path: str | Path, label: str) -> str:
    return find_first_existing(candidate_paths(path), label)


def safe_num(s, fill: float = 0.0) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).replace("\ufeff", "").strip() for c in out.columns]
    return out


def write_csv(df: pd.DataFrame, path: str | Path) -> str:
    path = Path(path)
    ensure_dir(path.parent)
    df = normalize_columns(df)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return norm_path(path)


def canonical_gridcode(df: pd.DataFrame) -> pd.DataFrame:
    out = normalize_columns(df)
    id_col = None
    for c in out.columns:
        low = str(c).strip().lower()
        if low in {"gridcode", "grid_code", "grid", "subbasin", "basinid", "basin_id", "id"}:
            id_col = c
            break
    if id_col is None:
        raise ValueError(f"No gridcode-like field found. Columns={list(out.columns)}")
    out = out.rename(columns={id_col: "GRIDCODE"})
    out["GRIDCODE"] = safe_num(out["GRIDCODE"]).astype(int)
    return out[out["GRIDCODE"] > 0].copy()


def rename_mean_only(df: pd.DataFrame, keep_extra: bool = True) -> pd.DataFrame:
    out = canonical_gridcode(df)
    mean_col = None
    for cand in ["MEAN", "Mean", "mean", "VALUE", "value", "grid_code"]:
        if cand in out.columns:
            mean_col = cand
            break
    if mean_col is not None and mean_col != "MEAN":
        out = out.rename(columns={mean_col: "MEAN"})
    if not keep_extra:
        if "MEAN" not in out.columns:
            raise ValueError(f"Cannot find MEAN field in table. Columns={list(out.columns)}")
        return out[["GRIDCODE", "MEAN"]].copy()
    return out


def normalize_fraction_frame(df: pd.DataFrame, id_cols: Sequence[str] = ("GRIDCODE", "Rowid", "ROWID", "OBJECTID", "FID")) -> pd.DataFrame:
    """Normalize class columns to fractions [0, 1]. Handles fractions, percent, and counts."""
    out = normalize_columns(df)
    class_cols = [c for c in out.columns if c not in id_cols]
    if not class_cols:
        return out
    vals = out[class_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0)
    row_sum = vals.sum(axis=1)
    med_sum = float(row_sum.replace(0, np.nan).median()) if np.isfinite(row_sum.replace(0, np.nan).median()) else 0.0
    max_val = float(vals.max().max()) if vals.size else 0.0

    if med_sum > 1.5:
        # Percent table: rows normally sum to around 100.
        if 50.0 <= med_sum <= 150.0 and max_val <= 100.0:
            vals = vals / 100.0
        else:
            vals = vals.div(row_sum.replace(0, np.nan), axis=0).fillna(0.0)
    vals = vals.clip(0.0, 1.0)
    out[class_cols] = vals
    return out


# =============================================================================
# Workbook reading and fallback conversion
# =============================================================================

def convert_excel_to_xlsx_if_needed(xls_path: str, out_dir: str) -> Optional[str]:
    ensure_dir(out_dir)
    xls_path = str(Path(xls_path).resolve())
    xlsx_path = str(Path(out_dir) / (Path(xls_path).stem + "_converted.xlsx"))
    if Path(xlsx_path).exists():
        return xlsx_path

    # Microsoft Excel COM on Windows.
    try:
        import win32com.client  # type: ignore
        log("Trying Excel COM conversion for .xls workbook ...")
        excel = win32com.client.DispatchEx("Excel.Application")
        excel.Visible = False
        excel.DisplayAlerts = False
        wb = excel.Workbooks.Open(xls_path)
        wb.SaveAs(xlsx_path, FileFormat=51)  # 51 = xlsx
        wb.Close(False)
        excel.Quit()
        if Path(xlsx_path).exists():
            return xlsx_path
    except Exception as e:
        log(f"[WARN] Excel COM conversion failed: {e}")

    # LibreOffice fallback if installed.
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice:
        try:
            log("Trying LibreOffice conversion for .xls workbook ...")
            cmd = [soffice, "--headless", "--convert-to", "xlsx", "--outdir", out_dir, xls_path]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            produced = str(Path(out_dir) / (Path(xls_path).stem + ".xlsx"))
            if Path(produced).exists():
                if produced != xlsx_path:
                    shutil.copy2(produced, xlsx_path)
                return xlsx_path
            # LibreOffice may sanitize names; take the newest xlsx in out_dir as a fallback.
            xlsx_candidates = sorted(Path(out_dir).glob("*.xlsx"), key=lambda q: q.stat().st_mtime, reverse=True)
            if xlsx_candidates:
                shutil.copy2(xlsx_candidates[0], xlsx_path)
                return xlsx_path
        except Exception as e:
            log(f"[WARN] LibreOffice conversion failed: {e}")
    return None


def read_excel_sheet_robust(workbook: str, sheet_name: str, tmp_dir: str) -> pd.DataFrame:
    workbook = require_exists(workbook, "sub_attributions workbook")
    try:
        df = pd.read_excel(workbook, sheet_name=sheet_name)
        return normalize_columns(df)
    except Exception as e:
        log(f"[WARN] pandas.read_excel failed for {workbook} sheet={sheet_name}: {e}")
        converted = convert_excel_to_xlsx_if_needed(workbook, tmp_dir)
        if converted:
            df = pd.read_excel(converted, sheet_name=sheet_name)
            return normalize_columns(df)
        # Last-resort uploaded/test fallback: look for any converted sub_attributions xlsx beside the script.
        here = Path(__file__).resolve().parent
        for root in [here, Path("/mnt/data")]:
            for alt in sorted(root.glob("**/sub_attributions*.xlsx")):
                try:
                    df = pd.read_excel(alt, sheet_name=sheet_name)
                    log(f"Using fallback workbook {alt} for sheet={sheet_name}")
                    return normalize_columns(df)
                except Exception:
                    pass
        raise RuntimeError(
            "Cannot read the workbook. Install xlrd for .xls, or save sub_attributions.xls as .xlsx. "
            f"Original error: {e}"
        )


# =============================================================================
# CLCD and HWSD index handling
# =============================================================================

CLCD_CANONICAL = {
    1: "VALUE_1",  # Cropland
    2: "VALUE_2",  # Forest
    3: "VALUE_3",  # Shrub
    4: "VALUE_4",  # Grassland
    5: "VALUE_5",  # Water
    6: "VALUE_6",  # Snow/Ice
    7: "VALUE_7",  # Barren
    8: "VALUE_8",  # Impervious
    9: "VALUE_9",  # Wetland
}

CLCD_NAME_TO_ID = {
    "cropland": 1, "crop": 1, "cultivated": 1, "farmland": 1, "耕地": 1, "农田": 1,
    "forest": 2, "tree": 2, "林地": 2, "森林": 2,
    "shrub": 3, "shrubland": 3, "灌木": 3, "灌丛": 3,
    "grassland": 4, "grass": 4, "草地": 4,
    "water": 5, "waterbody": 5, "water bodies": 5, "水体": 5,
    "snow": 6, "ice": 6, "snow/ice": 6, "snowice": 6, "雪冰": 6, "冰雪": 6,
    "barren": 7, "bare": 7, "裸地": 7, "荒漠": 7, "未利用地": 7,
    "impervious": 8, "impervious surface": 8, "built-up": 8, "urban": 8, "建设用地": 8, "不透水面": 8, "城镇": 8,
    "wetland": 9, "湿地": 9,
}

REQUIRED_SOIL_COLUMNS = [
    "外露岩石", "水体", "冰川", "薄层土", "疏松岩性土", "砂性土", "冲积土", "潜育土", "有机土"
]


def load_clcd_index(config: OneClickConfig) -> Dict[str, int]:
    candidates = candidate_paths(
        config.clcd_index_xlsx,
        Path(config.gis_dir) / "CLCD_classificationsystem.xlsx",
        Path(config.weihe_root) / "CLCD_classificationsystem.xlsx",
    )
    try:
        p = find_first_existing(candidates, "CLCD_classificationsystem.xlsx")
        df = pd.read_excel(p)
        df = normalize_columns(df)
        mp = dict(CLCD_NAME_TO_ID)
        if {"ID", "Class"}.issubset(set(df.columns)):
            for _, row in df.iterrows():
                try:
                    cid = int(row["ID"])
                    name = str(row["Class"]).strip().lower()
                    if name:
                        mp[name] = cid
                except Exception:
                    pass
        log(f"Loaded CLCD index: {p}")
        return mp
    except Exception as e:
        log(f"[WARN] CLCD index not loaded; using built-in 1-9 mapping. {e}")
        return dict(CLCD_NAME_TO_ID)


def main_soil_group_name(x: object) -> str:
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return ""
    # Examples: 冲积土（FLUVISOLS） -> 冲积土
    for sep in ["（", "(", " "]:
        if sep in s:
            s = s.split(sep)[0].strip()
    return s


def load_soil_index(config: OneClickConfig) -> Dict[str, str]:
    """Build a flexible map from HWSD codes/names/abbreviations to Chinese soil group names."""
    out: Dict[str, str] = {}
    candidates_name = candidate_paths(
        config.hwsd_name_xlsx,
        Path(config.gis_dir) / "HWSD数据库土壤中文名称.xlsx",
        Path(config.weihe_root) / "HWSD数据库土壤中文名称.xlsx",
    )
    try:
        p = find_first_existing(candidates_name, "HWSD数据库土壤中文名称.xlsx")
        df = pd.read_excel(p, sheet_name=0)
        df = normalize_columns(df)
        for _, row in df.iterrows():
            group = main_soil_group_name(row.get("土壤分组", ""))
            trans = str(row.get("翻译名称", "")).strip()
            abbr = str(row.get("名称缩写", "")).strip()
            code = row.get("代码", "")
            if not group:
                group = trans
            if group:
                for key in [code, str(code), trans, abbr, group]:
                    k = str(key).strip()
                    if k and k.lower() != "nan":
                        out[k] = group
                        out[k.lower()] = group
                        try:
                            out[str(int(float(k)))] = group
                        except Exception:
                            pass
        log(f"Loaded HWSD Chinese-name index: {p}")
    except Exception as e:
        log(f"[WARN] HWSD Chinese-name index not loaded. {e}")

    candidates_smu = candidate_paths(
        config.hwsd_smu_xlsx,
        Path(config.gis_dir) / "HWSD2_SMU.xlsx",
        Path(config.weihe_root) / "HWSD2_SMU.xlsx",
    )
    try:
        p = find_first_existing(candidates_smu, "HWSD2_SMU.xlsx")
        df = pd.read_excel(p, sheet_name=0)
        df = normalize_columns(df)
        # Map HWSD soil-unit code fields to group if WRB2_CODE/FAO90 is available.
        # This is mostly an auxiliary check; sub_soil is usually already Chinese grouped.
        if "WRB2_CODE" in df.columns:
            for _, row in df.iterrows():
                code = row.get("WRB2_CODE", "")
                # If the Chinese-name index maps this code, propagate to SMU identifiers.
                group = out.get(str(code).strip()) or out.get(str(code).strip().lower())
                if group:
                    for key_col in ["ID", "HWSD2_SMU_ID", "WISE30s_SMU_ID", "HWSD1_SMU_ID"]:
                        if key_col in df.columns:
                            k = str(row.get(key_col, "")).strip()
                            if k and k.lower() != "nan":
                                out[k] = group
        log(f"Loaded HWSD2 SMU auxiliary index: {p}")
    except Exception as e:
        log(f"[WARN] HWSD2_SMU index not loaded. {e}")

    return out


def standardize_lucc_table(df: pd.DataFrame, clcd_name_to_id: Dict[str, int]) -> pd.DataFrame:
    """Convert CLCD/ArcGIS LUCC zonal table to VALUE_1..VALUE_9 fraction columns."""
    raw = canonical_gridcode(df)
    out = raw[["GRIDCODE"]].copy()
    for cid in range(1, 10):
        out[f"VALUE_{cid}"] = 0.0

    for c in raw.columns:
        if c in {"GRIDCODE", "Rowid", "ROWID", "OBJECTID", "FID"}:
            continue
        col = pd.to_numeric(raw[c], errors="coerce").fillna(0.0)
        target_id: Optional[int] = None
        name = str(c).strip()
        upper = name.upper()
        if upper.startswith("VALUE_"):
            try:
                target_id = int(upper.replace("VALUE_", ""))
            except Exception:
                target_id = None
        if target_id is None:
            # Numeric class column name, e.g. 1, 2, 3 or class_1.
            digits = "".join(ch for ch in name if ch.isdigit())
            if digits:
                try:
                    did = int(digits)
                    if 1 <= did <= 9:
                        target_id = did
                except Exception:
                    pass
        if target_id is None:
            key = name.strip().lower()
            target_id = clcd_name_to_id.get(key)
        if target_id in CLCD_CANONICAL:
            out[f"VALUE_{target_id}"] = out[f"VALUE_{target_id}"] + col

    out = normalize_fraction_frame(out, id_cols=("GRIDCODE",))
    # Ensure all 9 CLCD fields exist; base model will rename these to hydrological LUCC categories.
    return out[["GRIDCODE"] + [f"VALUE_{i}" for i in range(1, 10)]].copy()


def standardize_soil_table(df: pd.DataFrame, soil_index: Dict[str, str]) -> pd.DataFrame:
    """Convert HWSD/ArcGIS soil zonal table to Chinese soil-group fraction columns."""
    raw = canonical_gridcode(df)
    out = pd.DataFrame({"GRIDCODE": raw["GRIDCODE"].values})

    for c in raw.columns:
        if c in {"GRIDCODE", "Rowid", "ROWID", "OBJECTID", "FID"}:
            continue
        name = str(c).replace("\ufeff", "").strip()
        values = pd.to_numeric(raw[c], errors="coerce").fillna(0.0)
        group = soil_index.get(name) or soil_index.get(name.lower())
        if group is None:
            try:
                group = soil_index.get(str(int(float(name))))
            except Exception:
                group = None
        if group is None:
            # Already a Chinese grouped column or an unmapped soil label; keep it.
            group = name
        group = main_soil_group_name(group)
        if not group:
            continue
        if group not in out.columns:
            out[group] = 0.0
        out[group] = out[group] + values

    for col in REQUIRED_SOIL_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0

    out = normalize_fraction_frame(out, id_cols=("GRIDCODE",))
    # Keep all original/mapped soil-group columns; base model extracts the columns it needs.
    first = ["GRIDCODE"]
    required = [c for c in REQUIRED_SOIL_COLUMNS if c in out.columns]
    rest = [c for c in out.columns if c not in set(first + required)]
    return out[first + required + rest].copy()


# =============================================================================
# Qobs and static input preparation
# =============================================================================

def prepare_qobs_huaxian(qobs_path: str, station: str, out_path: str) -> str:
    df = pd.read_csv(qobs_path)
    df = normalize_columns(df)
    date_col = None
    for c in df.columns:
        if str(c).strip().lower() in {"date", "time", "datetime", "day", "日期"}:
            date_col = c
            break
    if date_col is None:
        raise ValueError(f"Qobs file has no date column. Columns={list(df.columns)}")
    station_map = {str(c).strip().lower(): c for c in df.columns}
    station_col = station_map.get(station.lower())
    if station_col is None:
        # Try common Chinese name.
        station_col = station_map.get("华县") or station_map.get("huaxian")
    if station_col is None:
        raise ValueError(f"Station column '{station}' not found in Qobs file. Columns={list(df.columns)}")
    out = pd.DataFrame({
        "Date": pd.to_datetime(df[date_col], errors="coerce"),
        "qobs_m3s": pd.to_numeric(df[station_col], errors="coerce"),
    }).dropna(subset=["Date"]).copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    out = out.sort_values("Date")
    return write_csv(out, out_path)


def maybe_copy_or_prepare_static_inputs(config: OneClickConfig, prepared_dir: str) -> Dict[str, str]:
    gis = Path(config.gis_dir)
    ensure_dir(prepared_dir)
    tmp_excel_dir = str(Path(prepared_dir) / "excel_converted")

    xls = find_first_existing(candidate_paths(
        config.sub_attr_xls,
        Path(config.weihe_root) / "sub_attributions.xls",
        Path(config.weihe_root) / "sub_attributions_percent.xls",
        gis / "sub_attributions.xls",
        gis / "sub_attributions_percent.xls",
    ), "sub_attributions workbook")

    clcd_index = load_clcd_index(config)
    soil_index = load_soil_index(config)

    prepared: Dict[str, str] = {}

    # LUCC and SOIL, using explicit indices for robust standardization.
    lucc_raw = read_excel_sheet_robust(xls, config.sheet_lucc, tmp_excel_dir)
    lucc = standardize_lucc_table(lucc_raw, clcd_index)
    prepared["lucc"] = write_csv(lucc, Path(prepared_dir) / "weihe_lucc.csv")
    log(f"Prepared lucc with CLCD mapping: {prepared['lucc']}")

    soil_raw = read_excel_sheet_robust(xls, config.sheet_soil, tmp_excel_dir)
    soil = standardize_soil_table(soil_raw, soil_index)
    prepared["soil"] = write_csv(soil, Path(prepared_dir) / "weihe_soil.csv")
    log(f"Prepared soil with HWSD mapping: {prepared['soil']}")

    # Other ArcGIS-derived sheets.
    for key, sheet in {
        "slope": config.sheet_slope,
        "fa": config.sheet_fa,
        "falog": config.sheet_falog,
        "twi": config.sheet_twi,
    }.items():
        df = read_excel_sheet_robust(xls, sheet, tmp_excel_dir)
        if key in {"fa", "falog", "twi"}:
            df = rename_mean_only(df, keep_extra=True)
        else:
            df = canonical_gridcode(df)
        prepared[key] = write_csv(df, Path(prepared_dir) / f"weihe_{key}.csv")
        log(f"Prepared {key}: {prepared[key]}")

    # Elevation table.
    elev_path = find_first_existing(candidate_paths(
        gis / "sub_elevation.csv",
        gis / "weihe_elev.csv",
        gis / "weihe_elevation.csv",
        Path(config.weihe_root) / "sub_elevation.csv",
    ), "sub_elevation.csv")
    elev = pd.read_csv(elev_path)
    elev = canonical_gridcode(elev)
    prepared["elev"] = write_csv(elev, Path(prepared_dir) / "weihe_elev.csv")
    log(f"Prepared elev: {prepared['elev']}")

    # NDVI indicators.
    for key, candidates in {
        "ndvi_mean": candidate_paths(gis / "weihe_ndvi_mean.csv", Path(config.weihe_root) / "weihe_ndvi_mean.csv"),
        "ndvi_amp": candidate_paths(gis / "weihe_ndvi_amp.csv", Path(config.weihe_root) / "weihe_ndvi_amp.csv"),
        "ndvi_trend": candidate_paths(gis / "weihe_ndvi_trend.csv", Path(config.weihe_root) / "weihe_ndvi_trend.csv"),
    }.items():
        src = find_first_existing(candidates, key)
        df = pd.read_csv(src)
        df = rename_mean_only(df, keep_extra=False)
        prepared[key] = write_csv(df, Path(prepared_dir) / f"{key}.csv")
        log(f"Prepared {key}: {prepared[key]}")

    # Routing table.
    routing_src = find_first_existing(candidate_paths(
        gis / "routing.csv",
        gis / "weihe_routing.csv",
        Path(config.weihe_root) / "routing.csv",
    ), "routing.csv")
    routing = pd.read_csv(routing_src)
    routing = normalize_columns(routing)
    cols_lower = {c.lower(): c for c in routing.columns}
    if "from" not in cols_lower or "to" not in cols_lower:
        raise ValueError(f"Routing table must contain from/to columns. Columns={list(routing.columns)}")
    routing = routing.rename(columns={cols_lower["from"]: "from", cols_lower["to"]: "to"})[["from", "to"]]
    routing["from"] = safe_num(routing["from"]).astype(int)
    routing["to"] = safe_num(routing["to"]).astype(int)
    routing = routing[(routing["from"] > 0) & (routing["to"] > 0) & (routing["from"] != routing["to"])].drop_duplicates()
    prepared["routing"] = write_csv(routing, Path(prepared_dir) / "weihe_routing.csv")
    log(f"Prepared routing: {prepared['routing']}")

    # Huaxian Qobs.
    qobs_src = require_exists(config.qobs, "Weihe Huaxian Qobs")
    prepared["qobs"] = prepare_qobs_huaxian(qobs_src, config.qobs_station, str(Path(prepared_dir) / "weihe_huaxian_qobs_1980_2009.csv"))
    log(f"Prepared qobs: {prepared['qobs']}")

    # Forcing paths.
    prepared["cmfd"] = require_exists(config.cmfd, "CMFD forcing")
    prepared["pet"] = require_exists(config.pet, "GLEAM PET")

    # QA summary.
    qa = {
        "lucc_columns": list(lucc.columns),
        "soil_columns": list(soil.columns),
        "lucc_row_sum_minmax": [float(lucc.drop(columns=["GRIDCODE"]).sum(axis=1).min()), float(lucc.drop(columns=["GRIDCODE"]).sum(axis=1).max())],
        "soil_row_sum_minmax": [float(soil.drop(columns=["GRIDCODE"]).sum(axis=1).min()), float(soil.drop(columns=["GRIDCODE"]).sum(axis=1).max())],
        "prepared_paths": prepared,
    }
    with open(Path(prepared_dir) / "static_input_mapping_QA.json", "w", encoding="utf-8") as f:
        json.dump(qa, f, ensure_ascii=False, indent=2)

    return prepared


# =============================================================================
# Base model import and simulation
# =============================================================================

def import_base_model_module(model_script: str, config: OneClickConfig):
    model_script = require_exists(model_script, "model script")

    # Set original-script global constants via environment before import.
    os.environ["START_DATE"] = config.start_date
    os.environ["END_DATE"] = config.end_date
    os.environ["CAL_START"] = config.signature_start
    os.environ["CAL_END"] = config.signature_end
    os.environ["VAL_START"] = "1991-01-01"
    os.environ["VAL_END"] = "2000-12-31"
    os.environ["TEST_START"] = "2001-01-01"
    os.environ["TEST_END"] = config.end_date
    os.environ["DEVICE_MODE"] = config.device
    os.environ["LOCAL_WARMUP_DAYS"] = str(config.local_warmup_days)
    os.environ["EVAL_WARMUP_DAYS"] = str(config.eval_warmup_days)
    os.environ["RUN_ROOT"] = norm_path(config.run_root)
    os.environ["OUT_DIR"] = norm_path(config.out_dir)
    os.environ["CHECKPOINT_DIR"] = norm_path(Path(config.run_root) / "checkpoints")
    os.environ["LOG_DIR"] = norm_path(Path(config.run_root) / "logs")
    os.environ["STATUS_DIR"] = norm_path(Path(config.run_root) / "status")
    os.environ["RESUME"] = "0"
    os.environ["PLOT_OUTPUTS"] = "0"
    os.environ["STRICT_ROUTING"] = "0" if config.force_strict_routing_off else "1"
    os.environ["MAX_GPU_MEMORY_FRACTION"] = str(config.max_gpu_memory_fraction)
    os.environ["TORCH_NUM_THREADS"] = str(config.torch_threads)
    os.environ["OMP_NUM_THREADS"] = str(config.torch_threads)
    os.environ["MKL_NUM_THREADS"] = str(config.torch_threads)
    os.environ.setdefault("LSTM_HIDDEN_SIZE", "48")
    os.environ.setdefault("TOKEN_DIM", "8")
    os.environ.setdefault("PROTOTYPE_COUNT", "4")
    if config.allow_kmp_duplicate_runtime:
        os.environ["ALLOW_KMP_DUPLICATE_RUNTIME"] = "1"
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    spec = importlib.util.spec_from_file_location("trg_dhbv_dag_transferable_base", model_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import model script: {model_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_best_state(model: torch.nn.Module, best_state_path: str, device: torch.device) -> None:
    best_state_path = require_exists(best_state_path, "best model state")
    log(f"Loading trained state: {best_state_path}")
    try:
        payload = torch.load(best_state_path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(best_state_path, map_location=device)

    if isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    elif isinstance(payload, dict):
        state = payload
    else:
        raise RuntimeError(f"Unsupported checkpoint payload type: {type(payload)}")

    try:
        model.load_state_dict(state, strict=True)
        log("State loaded with strict=True.")
    except Exception as e:
        log(f"[WARN] strict=True load failed: {e}")
        missing, unexpected = model.load_state_dict(state, strict=False)
        log(f"State loaded with strict=False. missing={list(missing)}, unexpected={list(unexpected)}")
        if missing:
            raise RuntimeError("Missing keys when loading best state. Architecture may not match checkpoint.")


def tensor_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def compute_metrics(module, name: str, dates: pd.DatetimeIndex, qobs: np.ndarray, qsim: np.ndarray, start: str, end: str) -> dict:
    met = module.compute_metrics_for_period(name, dates, qobs, qsim, start, end)
    met["basin_key"] = "weihe"
    met["basin_name"] = "Weihe-Huaxian"
    met["station"] = "Huaxian"
    met["model_name"] = "TRG-dHBV-DAG transfer"
    met["model_type"] = "zero_shot_transfer_attribute_conditioned_dhbv_dag_mcrouting"
    return met


def save_transfer_outputs(module, model, forcing, out_dir: str, config: OneClickConfig) -> None:
    ensure_dir(out_dir)
    bdir = Path(out_dir) / "weihe"
    ensure_dir(bdir)
    model.eval()
    rt = model.runtimes[0]

    with torch.no_grad():
        out = model.forward_basin_range(0, 0, len(forcing.dates) - 1, 0, return_diag=True)

    dates = forcing.dates
    qsim = tensor_np(out["qsim_m3s"]).astype(float)
    qobs = forcing.qobs["qobs_m3s"].values.astype(float)

    eval_df = pd.DataFrame({
        "Date": dates,
        "Qobs_Huaxian_m3s": qobs,
        "Qsim_TRG_dHBV_DAG_transfer_m3s": qsim,
        "basin_key": "weihe",
        "station": "Huaxian",
        "outlet_gridcode": int(config.outlet_gridcode),
    })
    eval_path = Path(out_dir) / "qsim_qobs_weihe_huaxian.csv"
    eval_df.to_csv(eval_path, index=False, encoding="utf-8-sig")

    diag = pd.DataFrame({
        "Date": dates,
        "raw_p_mean_mm_d": tensor_np(out["raw_p_mean_mm_d"]),
        "corr_p_mean_mm_d": tensor_np(out["corr_p_mean_mm_d"]),
        "pet_mean_mm_d": tensor_np(out["pet_mean_mm_d"]),
        "aet_mean_mm_d": tensor_np(out["aet_mean_mm_d"]),
        "snow_melt_mean_mm_d": tensor_np(out["snow_melt_mean_mm_d"]),
        "ice_melt_mean_mm_d": tensor_np(out.get("ice_melt_mean_mm_d", torch.zeros_like(out["snow_melt_mean_mm_d"]))),
        "recharge_mean_mm_d": tensor_np(out["recharge_mean_mm_d"]),
        "quickflow_mean_mm_d": tensor_np(out["quickflow_mean_mm_d"]),
        "interflow_mean_mm_d": tensor_np(out["interflow_mean_mm_d"]),
        "baseflow_mean_mm_d": tensor_np(out["baseflow_mean_mm_d"]),
        "snowpack_mean_mm": tensor_np(out["snowpack_mean_mm"]),
        "soil_water_mean_mm": tensor_np(out["soil_water_mean_mm"]),
        "qdepth_before_route_mean_mm_d": tensor_np(out["qdepth_before_route_mean_mm_d"]),
        "route_storage_m3": tensor_np(out["route_storage_m3"]),
    })
    diag.to_csv(bdir / "water_balance_daily_weihe.csv", index=False, encoding="utf-8-sig")
    diag[["Date", "snowpack_mean_mm", "soil_water_mean_mm"]].to_csv(
        bdir / "hbv_storage_weihe.csv", index=False, encoding="utf-8-sig"
    )

    params = pd.DataFrame({"GRIDCODE": forcing.basin_ids, "basin_key": "weihe"})
    for name, val in out["params"].items():
        if getattr(val, "ndim", 0) == 1 and int(val.shape[0]) == len(forcing.basin_ids):
            params[name] = tensor_np(val)
    params.to_csv(bdir / "subbasin_parameters_weihe.csv", index=False, encoding="utf-8-sig")

    gate_summary = pd.DataFrame({
        "GRIDCODE": forcing.basin_ids,
        "basin_key": "weihe",
        "cryo_gate": rt.cryo_gate.detach().cpu().numpy(),
        "glacier_gate": rt.glacier_gate.detach().cpu().numpy(),
        "fast_gate": rt.fast_gate.detach().cpu().numpy(),
        "deep_gate": rt.deep_gate.detach().cpu().numpy(),
        "topo_level_n": rt.topo_level_n.detach().cpu().numpy(),
        "route_tau_factor": rt.route_tau_factor.detach().cpu().numpy(),
        "route_x_factor": rt.route_x_factor.detach().cpu().numpy(),
    })
    gate_summary.to_csv(bdir / "subbasin_gate_summary_weihe.csv", index=False, encoding="utf-8-sig")

    routing_df = rt.routing_topology_dataframe()
    routing_df["route_tau_days"] = tensor_np(out["route_tau"])
    routing_df["route_x_effective"] = tensor_np(out["route_x_effective"])
    routing_df["mc_C0"] = tensor_np(out["route_c0"])
    routing_df["mc_C1"] = tensor_np(out["route_c1"])
    routing_df["mc_C2"] = tensor_np(out["route_c2"])
    routing_df.to_csv(bdir / "routing_topology_weihe.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rt.routing.used_edges, columns=["from", "to"]).to_csv(
        bdir / "routing_edges_used_weihe.csv", index=False, encoding="utf-8-sig"
    )

    periods = {
        "transfer_full_1980_2009": ("1980-01-01", "2009-12-31"),
        "transfer_eval_1981_2009_after_1yr_warmup": ("1981-01-01", "2009-12-31"),
        "transfer_1981_1990": ("1981-01-01", "1990-12-31"),
        "transfer_1991_2000": ("1991-01-01", "2000-12-31"),
        "transfer_2001_2009": ("2001-01-01", "2009-12-31"),
    }
    metrics = []
    for pname, (s, e) in periods.items():
        metrics.append(compute_metrics(module, pname, dates, qobs, qsim, s, e))
    metrics_df = pd.DataFrame(metrics)
    first_cols = ["model_name", "model_type", "basin_key", "basin_name", "station", "period"]
    other_cols = [c for c in metrics_df.columns if c not in first_cols]
    metrics_df = metrics_df[first_cols + other_cols]
    metrics_df.to_csv(
        Path(out_dir) / "metrics_periods_weihe_m1_dynamic_lucc_transfer.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with open(Path(out_dir) / "metrics_periods_weihe_m1_dynamic_lucc_transfer.json", "w", encoding="utf-8") as f:
        json.dump(metrics_df.to_dict("records"), f, ensure_ascii=False, indent=2)

    summary = {
        "run_type": "weihe_m1_dynamic_lucc_transfer",
        "basin_key": "weihe",
        "basin_name": "Weihe-Huaxian",
        "outlet_name": config.outlet_name,
        "outlet_gridcode": int(config.outlet_gridcode),
        "model_script": norm_path(config.model_script),
        "best_state": norm_path(config.best_state),
        "date_range": [config.start_date, config.end_date],
        "hydroclimate_signature_period": [config.signature_start, config.signature_end],
        "common_subbasins_used": len(forcing.basin_ids),
        "routing_reaches_used": int(rt.routing.n_reaches),
        "routing_topology_levels": int(rt.routing.n_levels),
        "total_area_km2": float(np.sum(forcing.area_km2)),
        "mean_snow_melt_mm_d_1981_2009": float(diag.loc[(dates >= pd.Timestamp("1981-01-01")) & (dates <= pd.Timestamp("2009-12-31")), "snow_melt_mean_mm_d"].mean()),
        "mean_ice_melt_mm_d_1981_2009": float(diag.loc[(dates >= pd.Timestamp("1981-01-01")) & (dates <= pd.Timestamp("2009-12-31")), "ice_melt_mean_mm_d"].mean()),
        "mean_quickflow_mm_d_1981_2009": float(diag.loc[(dates >= pd.Timestamp("1981-01-01")) & (dates <= pd.Timestamp("2009-12-31")), "quickflow_mean_mm_d"].mean()),
        "mean_interflow_mm_d_1981_2009": float(diag.loc[(dates >= pd.Timestamp("1981-01-01")) & (dates <= pd.Timestamp("2009-12-31")), "interflow_mean_mm_d"].mean()),
        "mean_baseflow_mm_d_1981_2009": float(diag.loc[(dates >= pd.Timestamp("1981-01-01")) & (dates <= pd.Timestamp("2009-12-31")), "baseflow_mean_mm_d"].mean()),
        "route_tau_mean_days": float(params["route_tau"].mean()) if "route_tau" in params.columns else float("nan"),
        "route_x_effective_mean": float(routing_df["route_x_effective"].mean()),
        "metrics": metrics_df.to_dict("records"),
    }
    with open(Path(out_dir) / "run_summary_weihe_m1_dynamic_lucc_transfer.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if config.plots:
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(14, 4.8))
            plt.plot(eval_df["Date"], eval_df["Qobs_Huaxian_m3s"], linewidth=0.8, label="Observed Huaxian")
            plt.plot(eval_df["Date"], eval_df["Qsim_TRG_dHBV_DAG_transfer_m3s"], linewidth=0.8, label="Simulated transfer")
            plt.ylabel("Discharge (m$^3$ s$^{-1}$)")
            plt.title("Weihe-Huaxian zero-shot transfer simulation")
            plt.legend(frameon=False)
            plt.tight_layout()
            fig.savefig(Path(out_dir) / "qsim_qobs_weihe_huaxian.png", dpi=220)
            plt.close(fig)
        except Exception as e:
            log(f"[WARN] plotting failed: {e}")

    log("Final transfer metrics:")
    for _, r in metrics_df.iterrows():
        log(f"  {r['period']}: NSE={r['NSE']:.4f}, KGE={r['KGE']:.4f}, R={r['Pearson_R']:.4f}, PBIAS={r['PBIAS_percent']:.2f}%")
    log(f"Outputs written to: {out_dir}")


# =============================================================================
# Main one-click workflow
# =============================================================================

def main() -> None:
    config = CFG
    ensure_dir(config.out_dir)
    ensure_dir(config.run_root)
    ensure_dir(Path(config.run_root) / "logs")
    ensure_dir(Path(config.run_root) / "status")
    prepared_dir = str(Path(config.out_dir) / "prepared_inputs")
    ensure_dir(prepared_dir)

    if config.allow_kmp_duplicate_runtime:
        os.environ["ALLOW_KMP_DUPLICATE_RUNTIME"] = "1"
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    log("Preparing Weihe transfer inputs with CLCD/HWSD index standardization ...")
    prep = maybe_copy_or_prepare_static_inputs(config, prepared_dir)
    with open(Path(prepared_dir) / "prepared_paths.json", "w", encoding="utf-8") as f:
        json.dump(prep, f, ensure_ascii=False, indent=2)

    log("Importing base TRG-dHBV-DAG model script ...")
    m = import_base_model_module(config.model_script, config)
    m.set_seed(getattr(m, "SEED", 20260424))
    m.configure_torch_runtime()
    device = m.get_device()
    log(f"Using device={device}, torch_threads={torch.get_num_threads()}")

    cfg = m.BasinConfig(
        key="weihe",
        display_name="Weihe-Huaxian",
        qobs_path=prep["qobs"],
        cmfd_path=prep["cmfd"],
        pet_candidates=[prep["pet"]],
        lucc_path=prep["lucc"],
        soil_path=prep["soil"],
        elev_path=prep["elev"],
        fa_path=prep["fa"],
        falog_path=prep["falog"],
        slope_path=prep["slope"],
        twi_path=prep["twi"],
        ndvi_mean_path=prep["ndvi_mean"],
        ndvi_amp_path=prep["ndvi_amp"],
        ndvi_trend_path=prep["ndvi_trend"],
        routing_path=prep["routing"],
        outlet_gridcode=int(config.outlet_gridcode),
        outlet_name=config.outlet_name,
    )

    log("Building Weihe forcing/static pack ...")
    forcing = m.build_forcing_pack(cfg, basin_index=0)
    log("Instantiating TRG-dHBV-DAG model with Weihe runtime ...")
    model = m.MultiBasinLSTMHBVModel([forcing], device=device).to(device)
    load_best_state(model, config.best_state, device)

    log("Running zero-shot transfer simulation and saving outputs ...")
    save_transfer_outputs(m, model, forcing, config.out_dir, config)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            ensure_dir(CFG.out_dir)
            with open(Path(CFG.out_dir) / "run_error_oneclick.txt", "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        except Exception:
            pass
        sys.exit(1)
