#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Three-basin cooperative differentiable LSTM-HBV-DAG-MCRouting model (HESS-safe robust edition).

Basins
------
1. Jinsha River upstream of Pingshan
2. Jialing River
3. Xiangjiang River

Design
------
Shared LSTM parameter learner -> bounded HBV-like process parameters ->
fully differentiable DAG Muskingum-Cunge routing -> outlet discharge.

The process module is intentionally compact and robust for multi-basin training:
canopy interception, smooth rain/snow partition, degree-day snowmelt, regime-gated HBV
soil moisture accounting, quick/intermediate/base response reservoirs, and differentiable network
routing are all explicit and differentiable Torch operations.

Runtime is controlled by environment variables and a PowerShell launcher.
"""

from __future__ import annotations

import os
# ---- Runtime safety guards: must be set before numpy/pandas/torch/matplotlib imports.
# Avoid hard aborts on Windows when multiple OpenMP runtimes are pulled in by MKL/NumPy/PyTorch/Matplotlib.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("KMP_WARNINGS", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("NUMEXPR_MAX_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))
os.environ.setdefault("NUMEXPR_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "8"))

import json
import math
import random
import re
import sys
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Matplotlib is imported lazily only when PLOT_OUTPUTS=1. This avoids delayed OpenMP
# runtime collisions during long background calibration runs.
plt = None

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# Time periods: fixed for fair comparison with previous models.
# ============================================================
START_DATE = os.getenv("START_DATE", "1980-01-01")
END_DATE = os.getenv("END_DATE", "2018-12-31")
CAL_START = os.getenv("CAL_START", "1981-01-01")
CAL_END = os.getenv("CAL_END", "2010-12-31")
VAL_START = os.getenv("VAL_START", "2011-01-01")
VAL_END = os.getenv("VAL_END", "2012-12-31")
TEST_START = os.getenv("TEST_START", "2013-01-01")
TEST_END = os.getenv("TEST_END", "2018-12-31")

MODEL_VERSION = "yangtze_tribasin_lstm_hbv_dag_mcrouting_v2_openmp_hesssafe"

# ============================================================
# Runtime controls
# ============================================================
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = str(REPOSITORY_ROOT / "runs" / "yangtze_m0_static_lucc")
RUN_ROOT = os.getenv("RUN_ROOT", "").strip()
if RUN_ROOT:
    OUT_DIR = os.getenv("OUT_DIR", os.path.join(RUN_ROOT, "outputs"))
    CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", os.path.join(RUN_ROOT, "checkpoints"))
    LOG_DIR = os.getenv("LOG_DIR", os.path.join(RUN_ROOT, "logs"))
else:
    OUT_DIR = os.getenv("OUT_DIR", DEFAULT_OUT_DIR)
    CHECKPOINT_DIR = os.getenv("CHECKPOINT_DIR", os.path.join(OUT_DIR, "checkpoints"))
    LOG_DIR = os.getenv("LOG_DIR", OUT_DIR)
STATUS_DIR = os.getenv("STATUS_DIR", os.path.join(RUN_ROOT, "status") if RUN_ROOT else os.path.join(OUT_DIR, "status"))
STOP_FLAG_PATH = os.getenv("STOP_FLAG_PATH", os.path.join(STATUS_DIR, "STOP_REQUESTED.flag"))

EPOCHS = int(os.getenv("EPOCHS", "200"))
BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "20"))
CHECKPOINT_EVERY = int(os.getenv("CHECKPOINT_EVERY", str(BLOCK_SIZE)))
TRAIN_CHUNKS_PER_EPOCH = int(os.getenv("TRAIN_CHUNKS_PER_EPOCH", "20"))
MIN_VALID_OBS_PER_CHUNK = int(os.getenv("MIN_VALID_OBS_PER_CHUNK", "30"))
STRICT_CHUNK_VALIDATION = os.getenv("STRICT_CHUNK_VALIDATION", "0").strip().lower() in {"1", "true", "yes", "on"}

EARLY_STOPPING = os.getenv("EARLY_STOPPING", "1").strip().lower() not in {"0", "false", "no", "off"}
EARLY_STOP_PATIENCE = int(os.getenv("EARLY_STOP_PATIENCE", os.getenv("EARLY_STOP_PATIENCE_BLOCKS", "4")))
EARLY_STOP_MIN_DELTA = float(os.getenv("EARLY_STOP_MIN_DELTA", "0.0005"))
EARLY_STOP_START_EPOCH = int(os.getenv("EARLY_STOP_START_EPOCH", "80"))

LOCAL_WARMUP_DAYS = int(os.getenv("LOCAL_WARMUP_DAYS", "180"))
EVAL_WARMUP_DAYS = int(os.getenv("EVAL_WARMUP_DAYS", "365"))
SEED = int(os.getenv("SEED", "20260424"))
DEVICE_MODE = os.getenv("DEVICE_MODE", "auto")
DTYPE = torch.float32

LSTM_HIDDEN_SIZE = int(os.getenv("LSTM_HIDDEN_SIZE", "48"))
LSTM_NUM_LAYERS = int(os.getenv("LSTM_NUM_LAYERS", "1"))
LSTM_DROPOUT = float(os.getenv("LSTM_DROPOUT", "0.05"))
BASIN_EMBED_DIM = int(os.getenv("BASIN_EMBED_DIM", "4"))
INITIAL_LR = float(os.getenv("LEARNING_RATE", "0.006"))
MIN_LR = float(os.getenv("MIN_LR", "1.0e-5"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1.0e-4"))
GRAD_CLIP = float(os.getenv("GRAD_CLIP", "1.0"))
MAX_GPU_MEMORY_FRACTION = float(os.getenv("MAX_GPU_MEMORY_FRACTION", "0.72"))
PLOT_OUTPUTS = os.getenv("PLOT_OUTPUTS", "0").strip().lower() in {"1", "true", "yes", "on"}

PRE_SCALE = float(os.getenv("PRE_SCALE", "1.0"))
STRICT_ROUTING = os.getenv("STRICT_ROUTING", "1").strip().lower() not in {"0", "false", "no", "off"}
RESUME = os.getenv("RESUME", "1").strip().lower() not in {"0", "false", "no", "off"}
KEEP_EPOCH_CHECKPOINTS = os.getenv("KEEP_EPOCH_CHECKPOINTS", "0").strip().lower() not in {"0", "false", "no", "off"}
CLEAN_LATEST_AFTER_SUCCESS = os.getenv("CLEAN_LATEST_AFTER_SUCCESS", "0").strip().lower() in {"1", "true", "yes", "on"}
KEEP_CONSOLE_OPEN_ON_ERROR = os.getenv("KEEP_CONSOLE_OPEN_ON_ERROR", "0").strip().lower() in {"1", "true", "yes", "on"}

SECONDS_PER_DAY = 86400.0
MM_KM2_TO_M3 = 1000.0
EPS = 1.0e-7

# Loss weights inherited from the best-performing LSTM-HBV single-basin setup.
W_KGE = 1.00
W_NSE = 0.60
W_LOG = 0.35
W_BIAS = 1.40
W_HIGH = 0.25
W_LOW = 0.20
W_PARAM_PRIOR = 0.012
W_MASS = 0.025
W_ROUTE_PRIOR = 0.010

# ============================================================
# Basin configuration
# ============================================================
@dataclass
class BasinConfig:
    key: str
    display_name: str
    qobs_path: str | Sequence[str]
    cmfd_path: str
    pet_candidates: List[str]
    lucc_path: str
    soil_path: str
    elev_path: str
    fa_path: str
    falog_path: str
    slope_path: str
    twi_path: str
    ndvi_mean_path: str
    ndvi_amp_path: str
    ndvi_trend_path: str
    routing_path: str
    outlet_gridcode: Optional[int] = None
    outlet_name: str = "Outlet"


def _env_path(name: str, default: str) -> str:
    return os.getenv(name, default).replace("\\", "/")


def _env_int_or_none(name: str, default: Optional[int] = None) -> Optional[int]:
    v = os.getenv(name, "").strip()
    if v == "":
        return default
    try:
        return int(v)
    except Exception:
        return default


BASIN_CONFIGS: List[BasinConfig] = [
    BasinConfig(
        key="jinsha",
        display_name="Jinsha-Pingshan",
        qobs_path=_env_path("JINSHA_QOBS_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/discharge/pingshan_discharge_2018.csv"),
        cmfd_path=_env_path("JINSHA_CMFD_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/meteo/CMFD_jinshajiang_meteo.csv"),
        pet_candidates=[
            _env_path("JINSHA_GLEAM_PET_PATH", r"D:/data.etc/YREmomicZone/GLEAM_extract/GLEAM_PET_jinshajiang_subbasins.csv"),
            r"D:/data.etc/YREmomicZone/jinshajiang/meteo/GLEAM_PET_jinshajiang_subbasins.csv",
        ],
        lucc_path=_env_path("JINSHA_LUCC_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/jinshajiang_lucc_pct.csv"),
        soil_path=_env_path("JINSHA_SOIL_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/jinshajiang_soil_pct.csv"),
        elev_path=_env_path("JINSHA_ELEV_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_elev.csv"),
        fa_path=_env_path("JINSHA_FA_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_fa.csv"),
        falog_path=_env_path("JINSHA_FALOG_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_falog.csv"),
        slope_path=_env_path("JINSHA_SLOPE_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_subs_slope.csv"),
        twi_path=_env_path("JINSHA_TWI_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_twi.csv"),
        ndvi_mean_path=_env_path("JINSHA_NDVI_MEAN_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_ndvi_mean.csv"),
        ndvi_amp_path=_env_path("JINSHA_NDVI_AMP_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_ndvi_amp.csv"),
        ndvi_trend_path=_env_path("JINSHA_NDVI_TREND_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_ndvi_trend.csv"),
        routing_path=_env_path("JINSHA_ROUTING_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/js_routing.csv"),
        outlet_gridcode=_env_int_or_none("JINSHA_OUTLET_GRIDCODE", 303),
        outlet_name="Pingshan",
    ),
    BasinConfig(
        key="jialing",
        display_name="Jialing",
        qobs_path=[
            _env_path("JIALING_QOBS_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/flow/jialing__flow__2018.csv"),
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/jialing__flow__2018.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/jialing_flow_2018.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/jialingjiang_flow_2018.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/jialing_discharge_2018.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/csv/jialing__flow__2018.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/flow/csv/jialing_flow_2018.csv",
        ],
        cmfd_path=_env_path("JIALING_CMFD_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/meteo/CMFD_Jialing_meteo.csv"),
        pet_candidates=[
            _env_path("JIALING_GLEAM_PET_PATH", r"D:/data.etc/YREmomicZone/GLEAM_extract/GLEAM_PET_jialingjiang_subbasins.csv"),
            r"D:/data.etc/YREmomicZone/GLEAM_extract/GLEAM_PET_jialing_subbasins.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/meteo/GLEAM_PET_jialingjiang_subbasins.csv",
            r"D:/data.etc/YREmomicZone/jialingjiang/meteo/GLEAM_PET_jialing_subbasins.csv",
        ],
        lucc_path=_env_path("JIALING_LUCC_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jialingjiang_lucc_pct.csv"),
        soil_path=_env_path("JIALING_SOIL_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jialingjiang_soil_pct.csv"),
        elev_path=_env_path("JIALING_ELEV_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_elev.csv"),
        fa_path=_env_path("JIALING_FA_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_fa.csv"),
        falog_path=_env_path("JIALING_FALOG_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_falog.csv"),
        slope_path=_env_path("JIALING_SLOPE_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_subs_slope.csv"),
        twi_path=_env_path("JIALING_TWI_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_twi.csv"),
        ndvi_mean_path=_env_path("JIALING_NDVI_MEAN_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_ndvi_mean.csv"),
        ndvi_amp_path=_env_path("JIALING_NDVI_AMP_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_ndvi_amp.csv"),
        ndvi_trend_path=_env_path("JIALING_NDVI_TREND_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/jl_ndvi_trend.csv"),
        routing_path=_env_path("JIALING_ROUTING_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/JLRIVERNET_gridcode_routing.csv"),
        outlet_gridcode=_env_int_or_none("JIALING_OUTLET_GRIDCODE", None),
        outlet_name=os.getenv("JIALING_OUTLET_NAME", "Jialing outlet"),
    ),
    BasinConfig(
        key="xiangjiang",
        display_name="Xiangjiang",
        qobs_path=_env_path("XIANG_QOBS_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/discharge/xiangjiang_discharge_2018.csv"),
        cmfd_path=_env_path("XIANG_CMFD_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/meteo/CMFD_xiangjiang_meteo.csv"),
        pet_candidates=[
            _env_path("XIANG_GLEAM_PET_PATH", r"D:/data.etc/YREmomicZone/GLEAM_extract/GLEAM_PET_xiangjiang_subbasins.csv"),
            r"D:/data.etc/YREmomicZone/GLEAM_extract/GLEAM_PET_xiang_subbasins.csv",
            r"D:/data.etc/YREmomicZone/xiangjiang/meteo/GLEAM_PET_xiangjiang_subbasins.csv",
            r"D:/data.etc/YREmomicZone/xiangjiang/meteo/GLEAM_PET_xiang_subbasins.csv",
        ],
        lucc_path=_env_path("XIANG_LUCC_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xiangjiang_lucc_pct.csv"),
        soil_path=_env_path("XIANG_SOIL_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xiangjiang_soil_pct.csv"),
        elev_path=_env_path("XIANG_ELEV_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_elev.csv"),
        fa_path=_env_path("XIANG_FA_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_fa.csv"),
        falog_path=_env_path("XIANG_FALOG_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_falog.csv"),
        slope_path=_env_path("XIANG_SLOPE_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_subs_slope.csv"),
        twi_path=_env_path("XIANG_TWI_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_twi.csv"),
        ndvi_mean_path=_env_path("XIANG_NDVI_MEAN_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_ndvi_mean.csv"),
        ndvi_amp_path=_env_path("XIANG_NDVI_AMP_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_ndvi_amp.csv"),
        ndvi_trend_path=_env_path("XIANG_NDVI_TREND_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_ndvi_trend.csv"),
        routing_path=_env_path("XIANG_ROUTING_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/xj_rivernet_gridcode_routing.csv"),
        outlet_gridcode=_env_int_or_none("XIANG_OUTLET_GRIDCODE", None),
        outlet_name=os.getenv("XIANG_OUTLET_NAME", "Xiangjiang outlet"),
    ),
]

# ============================================================
# Logging
# ============================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

ensure_dir(OUT_DIR)
ensure_dir(CHECKPOINT_DIR)
ensure_dir(LOG_DIR)
ensure_dir(STATUS_DIR)
LOG_PATH = os.path.join(LOG_DIR, "run_log.txt")
STATUS_PATH = os.path.join(STATUS_DIR, "status.txt")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def write_status(msg: str) -> None:
    try:
        ensure_dir(STATUS_DIR)
        with open(STATUS_PATH, "w", encoding="utf-8") as f:
            f.write(f"{msg} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"RUN_ROOT={RUN_ROOT}\nOUT_DIR={OUT_DIR}\nCHECKPOINT_DIR={CHECKPOINT_DIR}\nLOG_DIR={LOG_DIR}\n")
    except Exception:
        pass


def stop_requested() -> bool:
    return bool(STOP_FLAG_PATH and os.path.exists(STOP_FLAG_PATH))

# ============================================================
# Runtime helpers
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch_runtime() -> None:
    n_threads = os.getenv("TORCH_NUM_THREADS", os.getenv("OMP_NUM_THREADS", "")).strip()
    if n_threads:
        try:
            torch.set_num_threads(max(1, int(n_threads)))
        except Exception:
            pass
    interop = os.getenv("TORCH_NUM_INTEROP_THREADS", "").strip()
    if interop:
        try:
            torch.set_num_interop_threads(max(1, int(interop)))
        except Exception:
            pass
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        try:
            torch.cuda.set_per_process_memory_fraction(float(MAX_GPU_MEMORY_FRACTION), device=torch.device("cuda:0"))
        except Exception as e:
            log(f"[WARN] Could not set CUDA memory fraction: {e}")


def get_device() -> torch.device:
    if DEVICE_MODE.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(DEVICE_MODE.lower())


def cuda_mem() -> str:
    if not torch.cuda.is_available():
        return "cuda=NA"
    return (
        f"cuda_alloc={torch.cuda.memory_allocated() // 1048576}MB "
        f"reserved={torch.cuda.memory_reserved() // 1048576}MB "
        f"max={torch.cuda.max_memory_allocated() // 1048576}MB"
    )


def torch_load_checkpoint(path: str, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def atomic_torch_save(payload: dict, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def state_dict_cpu(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

# ============================================================
# IO helpers
# ============================================================
def resolve_existing_path(path_or_candidates: str | Sequence[str], label: str) -> str:
    """Resolve a local data file robustly.

    Explicit candidates are checked first. If they fail, the function searches nearby
    folders and uses basin-specific discharge filename patterns. This fixes false
    FileNotFoundError when the actual file name uses variants such as
    jialing__flow__2018.csv instead of jialing_flow_2018.csv.
    """
    cands = [path_or_candidates] if isinstance(path_or_candidates, str) else list(path_or_candidates)
    cands = [str(x).strip().strip('\"').strip("'").replace("\\", "/") for x in cands if str(x).strip()]

    def _try_path(p: str) -> Optional[str]:
        pp = Path(p)
        if pp.exists():
            return str(pp)
        parent = pp.parent
        if parent.exists():
            target = pp.name.lower()
            for child in parent.iterdir():
                if child.name.lower() == target:
                    return str(child)
        return None

    for p in cands:
        hit = _try_path(p)
        if hit is not None:
            return hit

    # Search around the candidate directory by basename.
    searched_roots = []
    for p in cands:
        pp = Path(p)
        for root in [pp.parent, pp.parent.parent, pp.parent.parent.parent]:
            if root and root.exists() and str(root) not in searched_roots:
                searched_roots.append(str(root))
                base = pp.name
                try:
                    for child in root.rglob(base):
                        if child.is_file():
                            log(f"[PATH_FIX] Resolved {label} by basename search: {child}")
                            return str(child)
                    lower_base = base.lower()
                    for child in root.rglob("*"):
                        if child.is_file() and child.name.lower() == lower_base:
                            log(f"[PATH_FIX] Resolved {label} by case-insensitive search: {child}")
                            return str(child)
                except Exception:
                    pass

    # Basin-specific discharge-file fallbacks.
    lab = label.lower()
    roots: List[Path] = []
    patterns: List[str] = []
    if "jialing" in lab and "qobs" in lab:
        roots = [Path("D:/data.etc/YREmomicZone/jialingjiang")]
        patterns = [
            "jialing__flow__2018.csv",
            "jialing_flow_2018.csv",
            "*jialing*flow*2018*.csv",
            "*jialing*discharge*2018*.csv",
            "*flow*2018*.csv",
            "*discharge*2018*.csv",
        ]
    elif "xiang" in lab and "qobs" in lab:
        roots = [Path("D:/data.etc/YREmomicZone/xiangjiang")]
        patterns = ["xiangjiang_discharge_2018.csv", "*xiang*flow*2018*.csv", "*xiang*discharge*2018*.csv", "*flow*2018*.csv", "*discharge*2018*.csv"]
    elif "jinsha" in lab and "qobs" in lab:
        roots = [Path("D:/data.etc/YREmomicZone/jinshajiang")]
        patterns = ["pingshan_discharge_2018.csv", "*pingshan*discharge*2018*.csv", "*discharge*2018*.csv", "*flow*2018*.csv"]

    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            try:
                hits = sorted([x for x in root.rglob(pat) if x.is_file()])
            except Exception:
                hits = []
            if hits:
                log(f"[PATH_FIX] Resolved {label} by recursive fallback: {hits[0]}")
                return str(hits[0])

    raise FileNotFoundError(
        f"Cannot resolve {label}. Tried: {cands}. "
        f"Check the exact filename. For Jialing, both jialing_flow_2018.csv and "
        f"jialing__flow__2018.csv are now supported."
    )


def read_csv_any(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if p.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(p)
        df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
        return df
    last_err = None
    for enc in ["utf-8", "utf-8-sig", "gbk", "gb2312", "latin1"]:
        try:
            df = pd.read_csv(p, encoding=enc)
            df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
            return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read {path}: {last_err}")


def parse_date_col(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    out = df.copy()
    date_col = None
    for c in out.columns:
        if str(c).strip().lower() in {"date", "time", "datetime", "day", "日期"}:
            date_col = c
            break
    if date_col is None:
        raise ValueError(f"{table_name}: no date column found. Available columns: {list(out.columns)[:40]}")
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out = out.rename(columns={date_col: "Date"}).dropna(subset=["Date"]).copy()
    out["Date"] = out["Date"].dt.floor("D")
    return out


def safe_num(x, fill: float = 0.0) -> pd.Series:
    return pd.to_numeric(x, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(fill)


def find_first_existing(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    mp = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        hit = mp.get(str(cand).strip().lower())
        if hit is not None:
            return hit
    return None


def must_find_col(df: pd.DataFrame, candidates: Sequence[str], table_name: str) -> str:
    col = find_first_existing(df.columns, candidates)
    if col is None:
        raise ValueError(f"{table_name}: cannot find columns {candidates}. Available={list(df.columns)[:60]}")
    return col


def rename_id_col(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    out = df.copy()
    id_col = must_find_col(out, ["GRIDCODE", "gridcode", "GridCode", "GRID_CODE", "grid_code", "Subbasin", "subbasin", "BasinID", "basin_id", "ID", "id"], table_name)
    out = out.rename(columns={id_col: "GRIDCODE"})
    out["GRIDCODE"] = safe_num(out["GRIDCODE"]).astype(int)
    return out[out["GRIDCODE"] > 0].copy()


def normalize_fraction_series(s: pd.Series) -> pd.Series:
    x = safe_num(s).astype(float)
    finite = x[np.isfinite(x)]
    if len(finite) and finite.quantile(0.95) > 1.5:
        x = x / 100.0
    return x.clip(0.0, 1.0)


def minmax01(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    a = np.where(np.isfinite(a), a, np.nan)
    lo = np.nanmin(a) if np.isfinite(a).any() else 0.0
    hi = np.nanmax(a) if np.isfinite(a).any() else 1.0
    if abs(hi - lo) < 1.0e-12:
        return np.zeros_like(a, dtype=float)
    return (np.nan_to_num(a, nan=lo) - lo) / (hi - lo)


def numeric_or_zero(df: pd.DataFrame, col_name: str) -> pd.Series:
    if col_name in df.columns:
        return safe_num(df[col_name])
    return pd.Series(np.zeros(len(df), dtype=float), index=df.index)


def get_prefixed_ids(columns: Iterable[str], prefixes: Sequence[str]) -> Dict[int, str]:
    cols = [str(c).replace("\ufeff", "").strip() for c in columns]
    for prefix in prefixes:
        pat = re.compile(rf"^{re.escape(prefix)}(\d+)$", flags=re.IGNORECASE)
        out: Dict[int, str] = {}
        for c in cols:
            m = pat.match(c)
            if m:
                out[int(m.group(1))] = c
        if out:
            return out
    return {}


def list_ids_from_prefixed_map(mp: Dict[int, str]) -> set:
    return set(int(k) for k in mp.keys())


def aggregate_cmfd_daily(df: pd.DataFrame) -> pd.DataFrame:
    pre_cols = [c for c in df.columns if str(c).upper().startswith("PRE_")]
    other_cols = [c for c in df.columns if c != "Date" and c not in pre_cols]
    if pre_cols:
        a = df[["Date"] + pre_cols].groupby("Date", as_index=False).sum(numeric_only=True)
    else:
        a = pd.DataFrame({"Date": df["Date"].drop_duplicates().sort_values()})
    if other_cols:
        b = df[["Date"] + other_cols].groupby("Date", as_index=False).mean(numeric_only=True)
    else:
        b = pd.DataFrame({"Date": df["Date"].drop_duplicates().sort_values()})
    return a.merge(b, on="Date", how="outer").sort_values("Date").reset_index(drop=True)

# ============================================================
# Routing helpers
# ============================================================
def read_routing_table(path: str) -> List[Tuple[int, int]]:
    df = read_csv_any(path)
    from_col = must_find_col(df, ["from", "FROM", "From", "from_gridcode", "FROM_GRIDCODE", "gridcode_from", "upstream", "UPSTREAM", "source", "SOURCE"], "ROUTING")
    to_col = must_find_col(df, ["to", "TO", "To", "to_gridcode", "TO_GRIDCODE", "gridcode_to", "downstream", "DOWNSTREAM", "target", "TARGET"], "ROUTING")
    tmp = df[[from_col, to_col]].copy()
    tmp[from_col] = pd.to_numeric(tmp[from_col], errors="coerce")
    tmp[to_col] = pd.to_numeric(tmp[to_col], errors="coerce")
    tmp = tmp.dropna().copy()
    tmp[from_col] = tmp[from_col].astype(int)
    tmp[to_col] = tmp[to_col].astype(int)
    tmp = tmp[(tmp[from_col] > 0) & (tmp[to_col] > 0) & (tmp[from_col] != tmp[to_col])]
    edges: List[Tuple[int, int]] = []
    seen = set()
    downstream: Dict[int, int] = {}
    for f, t in tmp[[from_col, to_col]].itertuples(index=False, name=None):
        f, t = int(f), int(t)
        if (f, t) in seen:
            continue
        seen.add((f, t))
        if f in downstream and downstream[f] != t:
            raise ValueError(f"ROUTING: GRIDCODE {f} has multiple downstream targets: {downstream[f]} and {t}")
        downstream[f] = t
        edges.append((f, t))
    if not edges:
        raise ValueError(f"ROUTING: no valid edges in {path}")
    return edges


def infer_outlet_gridcode(common_ids: Sequence[int], edges: Sequence[Tuple[int, int]]) -> int:
    common = set(int(x) for x in common_ids)
    froms = {int(f) for f, _ in edges if int(f) in common}
    tos = {int(t) for _, t in edges if int(t) in common}
    candidates = sorted([x for x in common if x in tos and x not in froms])
    if len(candidates) == 1:
        return int(candidates[0])
    candidates = sorted([x for x in common if x not in froms])
    if len(candidates) == 1:
        return int(candidates[0])
    # Fallback: use the largest gridcode, but log loudly. Users can override by environment variable.
    if not candidates:
        candidates = sorted(common)
    out = int(candidates[-1])
    log(f"[WARN] Multiple/uncertain routing terminal candidates; inferred outlet GRIDCODE={out}. Override with *_OUTLET_GRIDCODE if needed.")
    return out


def select_upstream_common_ids(common_ids: Sequence[int], edges: Sequence[Tuple[int, int]], outlet_gridcode: int) -> List[int]:
    common = set(int(x) for x in common_ids)
    if int(outlet_gridcode) not in common:
        raise ValueError(f"Outlet GRIDCODE {outlet_gridcode} is not present in common forcing/static IDs.")
    rev: Dict[int, List[int]] = {}
    for f, t in set((int(f), int(t)) for f, t in edges):
        if f in common and t in common:
            rev.setdefault(t, []).append(f)
    selected = {int(outlet_gridcode)}
    stack = [int(outlet_gridcode)]
    while stack:
        node = stack.pop()
        for pred in rev.get(node, []):
            if pred not in selected:
                selected.add(pred)
                stack.append(pred)
    if len(selected) <= 1:
        msg = f"Only outlet {outlet_gridcode} selected from routing graph; check routing table."
        if STRICT_ROUTING:
            raise ValueError(msg)
        log(f"[WARN] {msg} Continuing with all common IDs because STRICT_ROUTING=0.")
        return sorted(common)
    excluded = sorted(common - selected)
    if excluded:
        log(f"Routing selection excluded {len(excluded)} common IDs not draining to outlet {outlet_gridcode}.")
    return sorted(selected)


@dataclass
class RoutingTopology:
    downstream_index: np.ndarray
    downstream_gridcode: List[int]
    topo_levels: List[List[int]]
    topo_order: List[int]
    topo_level_of_node: List[int]
    outlet_index: int
    used_edges: List[Tuple[int, int]]

    @property
    def n_levels(self) -> int:
        return len(self.topo_levels)

    @property
    def n_reaches(self) -> int:
        return len(self.used_edges)


def build_routing_topology(basin_ids: Sequence[int], edges: Sequence[Tuple[int, int]], outlet_gridcode: int) -> RoutingTopology:
    ids = [int(x) for x in basin_ids]
    id_to_idx = {g: i for i, g in enumerate(ids)}
    if int(outlet_gridcode) not in id_to_idx:
        raise ValueError(f"Outlet GRIDCODE {outlet_gridcode} not in selected basin IDs.")
    n = len(ids)
    down_idx = np.full(n, -1, dtype=np.int64)
    down_grid = [-1 for _ in range(n)]
    used: List[Tuple[int, int]] = []
    for f, t in edges:
        f, t = int(f), int(t)
        if f == int(outlet_gridcode):
            continue
        if f in id_to_idx and t in id_to_idx:
            i, j = id_to_idx[f], id_to_idx[t]
            if down_idx[i] >= 0 and int(down_idx[i]) != j:
                raise ValueError(f"Selected routing graph is not single-downstream at GRIDCODE {f}.")
            down_idx[i] = j
            down_grid[i] = t
            used.append((f, t))
    bad = []
    for g, i in id_to_idx.items():
        seen = set()
        cur = i
        reached = False
        while cur >= 0 and cur not in seen:
            seen.add(cur)
            if ids[cur] == int(outlet_gridcode):
                reached = True
                break
            cur = int(down_idx[cur])
        if not reached:
            bad.append(g)
    if bad:
        raise ValueError(f"Nodes do not reach outlet {outlet_gridcode}: {bad[:20]}")
    indeg = np.zeros(n, dtype=np.int64)
    for j in down_idx:
        if int(j) >= 0:
            indeg[int(j)] += 1
    levels: List[List[int]] = []
    order: List[int] = []
    level_of = [-1] * n
    current = [int(i) for i in np.where(indeg == 0)[0].tolist()]
    level = 0
    while current:
        current = sorted(current, key=lambda idx: ids[idx])
        levels.append(current)
        order.extend(current)
        for i in current:
            level_of[i] = level
        nxt: List[int] = []
        for i in current:
            j = int(down_idx[i])
            if j >= 0:
                indeg[j] -= 1
                if indeg[j] == 0:
                    nxt.append(j)
        current = nxt
        level += 1
    if len(order) != n:
        raise ValueError("Routing table is not a DAG or contains a cycle.")
    return RoutingTopology(down_idx, down_grid, levels, order, level_of, id_to_idx[int(outlet_gridcode)], used)

# ============================================================
# Static and forcing pack
# ============================================================
def build_static_table(cfg: BasinConfig) -> pd.DataFrame:
    log(f"[{cfg.key}] Reading static GIS attributes...")
    lucc = rename_id_col(read_csv_any(resolve_existing_path(cfg.lucc_path, f"{cfg.key} LUCC")), "LUCC")
    soil = rename_id_col(read_csv_any(resolve_existing_path(cfg.soil_path, f"{cfg.key} SOIL")), "SOIL")
    elev = rename_id_col(read_csv_any(resolve_existing_path(cfg.elev_path, f"{cfg.key} ELEV")), "ELEV")
    fa = rename_id_col(read_csv_any(resolve_existing_path(cfg.fa_path, f"{cfg.key} FA")), "FA")
    falog = rename_id_col(read_csv_any(resolve_existing_path(cfg.falog_path, f"{cfg.key} FALOG")), "FALOG")
    slope = rename_id_col(read_csv_any(resolve_existing_path(cfg.slope_path, f"{cfg.key} SLOPE")), "SLOPE")
    twi = rename_id_col(read_csv_any(resolve_existing_path(cfg.twi_path, f"{cfg.key} TWI")), "TWI")
    ndvi_mean = rename_id_col(read_csv_any(resolve_existing_path(cfg.ndvi_mean_path, f"{cfg.key} NDVI_MEAN")), "NDVI_MEAN")
    ndvi_amp = rename_id_col(read_csv_any(resolve_existing_path(cfg.ndvi_amp_path, f"{cfg.key} NDVI_AMP")), "NDVI_AMP")
    ndvi_trend = rename_id_col(read_csv_any(resolve_existing_path(cfg.ndvi_trend_path, f"{cfg.key} NDVI_TREND")), "NDVI_TREND")

    lucc = lucc.rename(columns={
        "VALUE_1": "cropland", "VALUE_2": "forest", "VALUE_3": "shrub", "VALUE_4": "grassland",
        "VALUE_5": "water_lu", "VALUE_6": "snowice_lu", "VALUE_7": "barren_lu",
        "VALUE_8": "impervious_lu", "VALUE_9": "wetland_lu",
    })
    lucc_cols = ["cropland", "forest", "shrub", "grassland", "water_lu", "snowice_lu", "barren_lu", "impervious_lu", "wetland_lu"]
    for c in lucc_cols:
        if c not in lucc.columns:
            lucc[c] = 0.0
        lucc[c] = normalize_fraction_series(lucc[c])
    lucc = lucc[["GRIDCODE"] + lucc_cols].copy()

    for c in soil.columns:
        if c != "GRIDCODE":
            soil[c] = normalize_fraction_series(soil[c])
    soil["rock_frac"] = numeric_or_zero(soil, "外露岩石")
    soil["water_frac_soil"] = numeric_or_zero(soil, "水体")
    soil["glacier_frac"] = numeric_or_zero(soil, "冰川")
    soil["thin_frac"] = numeric_or_zero(soil, "薄层土")
    soil["loose_frac"] = numeric_or_zero(soil, "疏松岩性土") + numeric_or_zero(soil, "砂性土") + numeric_or_zero(soil, "冲积土")
    soil["wet_frac"] = numeric_or_zero(soil, "潜育土") + numeric_or_zero(soil, "有机土")
    for c in ["rock_frac", "water_frac_soil", "glacier_frac", "thin_frac", "loose_frac", "wet_frac"]:
        soil[c] = normalize_fraction_series(soil[c])
    soil = soil[["GRIDCODE", "rock_frac", "water_frac_soil", "glacier_frac", "thin_frac", "loose_frac", "wet_frac"]].copy()

    area_col = must_find_col(elev, ["area", "Area", "AREA", "Shape_Area", "shape_area", "AREA_KM2", "area_km2"], "ELEV")
    mean_col = must_find_col(elev, ["MEAN", "Mean", "mean", "elev_mean", "ELEV_MEAN"], "ELEV")
    relief_col = find_first_existing(elev.columns, ["RELIEF", "Relief", "relief", "RANGE", "range", "STD", "std"])
    if relief_col is None:
        elev["relief_tmp"] = 0.0
        relief_col = "relief_tmp"
    elev = elev[["GRIDCODE", area_col, mean_col, relief_col]].rename(columns={area_col: "area_raw", mean_col: "elev_mean", relief_col: "relief"})
    elev["area_km2"] = safe_num(elev["area_raw"])
    if float(elev["area_km2"].sum()) > 5.0e6 or float(elev["area_km2"].median()) > 1.0e5 or "shape_area" in str(area_col).lower():
        elev["area_km2"] = elev["area_km2"] / 1.0e6
    elev = elev[["GRIDCODE", "area_km2", "elev_mean", "relief"]].copy()

    def mean_table(df: pd.DataFrame, table: str, out_name: str) -> pd.DataFrame:
        c = must_find_col(df, ["MEAN", "Mean", "mean", out_name], table)
        return df[["GRIDCODE", c]].rename(columns={c: out_name})

    fa = mean_table(fa, "FA", "fa_mean")
    falog = mean_table(falog, "FALOG", "falog_mean")
    twi = mean_table(twi, "TWI", "twi_mean")
    ndvi_mean = mean_table(ndvi_mean, "NDVI_MEAN", "ndvi_mean")
    ndvi_amp = mean_table(ndvi_amp, "NDVI_AMP", "ndvi_amp")
    ndvi_trend = mean_table(ndvi_trend, "NDVI_TREND", "ndvi_trend")
    slope_mean_col = must_find_col(slope, ["MEAN", "Mean", "mean", "slope_mean"], "SLOPE")
    slope_p90_col = find_first_existing(slope.columns, ["PCT90", "pct90", "P90", "p90"])
    slope = slope[["GRIDCODE", slope_mean_col] + ([slope_p90_col] if slope_p90_col else [])].rename(columns={slope_mean_col: "slope_mean"})
    slope["slope_p90"] = slope[slope_p90_col] if slope_p90_col else slope["slope_mean"]

    st = lucc.copy()
    for df in [soil, elev, fa, falog, slope[["GRIDCODE", "slope_mean", "slope_p90"]], twi, ndvi_mean, ndvi_amp, ndvi_trend]:
        st = st.merge(df, on="GRIDCODE", how="outer")
    st = st.fillna(0.0)
    st["veg_frac"] = st[["cropland", "forest", "shrub", "grassland", "wetland_lu"]].sum(axis=1).clip(0.0, 1.0)
    st["water_frac"] = np.maximum(st["water_lu"].values, st["water_frac_soil"].values)
    st["snowice_frac"] = np.maximum(st["snowice_lu"].values, st["glacier_frac"].values)
    st["impervious_frac"] = st["impervious_lu"].clip(0.0, 1.0)
    st["barren_frac"] = st["barren_lu"].clip(0.0, 1.0)
    numeric_cols = [
        "area_km2", "elev_mean", "relief", "slope_mean", "slope_p90", "twi_mean", "fa_mean", "falog_mean",
        "ndvi_mean", "ndvi_amp", "ndvi_trend", "veg_frac", "forest", "grassland", "cropland",
        "snowice_frac", "glacier_frac", "impervious_frac", "barren_frac", "water_frac", "rock_frac", "thin_frac", "loose_frac", "wet_frac",
    ]
    for c in numeric_cols:
        if c not in st.columns:
            st[c] = 0.0
        st[c] = safe_num(st[c])
        st[c + "_n"] = minmax01(st[c].values)
    st["log_area_n"] = minmax01(np.log1p(np.maximum(st["area_km2"].values, 0.0)))
    st = st.sort_values("GRIDCODE").reset_index(drop=True)
    log(f"[{cfg.key}] Static loaded: {len(st)} subbasins; raw/static area={st['area_km2'].sum():.2f} km2")
    return st


@dataclass
class ForcingPack:
    cfg: BasinConfig
    basin_index: int
    dates: pd.DatetimeIndex
    basin_ids: List[int]
    static_df: pd.DataFrame
    qobs: pd.DataFrame
    area_km2: np.ndarray
    pre: np.ndarray
    temp: np.ndarray
    pet: np.ndarray
    monthly_climate: np.ndarray
    routing_edges: List[Tuple[int, int]]
    outlet_gridcode: int
    outlet_name: str


def _reindex_daily_numeric(df: pd.DataFrame, dates: pd.DatetimeIndex, value_cols: Sequence[str], fill_precip: bool = False) -> pd.DataFrame:
    base = pd.DataFrame({"Date": dates})
    out = base.merge(df[["Date"] + list(value_cols)], on="Date", how="left")
    for c in value_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if fill_precip:
            out[c] = out[c].fillna(0.0)
        else:
            out[c] = out[c].interpolate(limit_direction="both").ffill().bfill().fillna(0.0)
    return out


def build_monthly_climate(dates: pd.DatetimeIndex, pre: np.ndarray, temp: np.ndarray, pet: np.ndarray) -> np.ndarray:
    months = np.asarray(dates.month)
    cal_mask = (dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END))
    nbas = pre.shape[1]
    feat = np.zeros((nbas, 12, 6), dtype=np.float32)
    for m in range(1, 13):
        idx = np.where(cal_mask & (months == m))[0]
        if len(idx) == 0:
            continue
        p_m = pre[idx].mean(axis=0)
        t_m = temp[idx].mean(axis=0)
        pet_m = pet[idx].mean(axis=0)
        pdd = np.maximum(temp[idx], 0.0).mean(axis=0)
        ndd = np.maximum(-temp[idx], 0.0).mean(axis=0)
        snow_proxy = (pre[idx] * (temp[idx] <= 0.0)).mean(axis=0)
        feat[:, m - 1, :] = np.stack([p_m, t_m, pet_m, pdd, ndd, snow_proxy], axis=1)
    mu = np.nanmean(feat.reshape(-1, feat.shape[-1]), axis=0)
    sd = np.nanstd(feat.reshape(-1, feat.shape[-1]), axis=0) + 1.0e-6
    feat = (feat - mu.reshape(1, 1, -1)) / sd.reshape(1, 1, -1)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_forcing_pack(cfg: BasinConfig, basin_index: int) -> ForcingPack:
    log(f"[{cfg.key}] Building forcing/static pack...")
    static_df = build_static_table(cfg)
    static_ids = set(safe_num(static_df["GRIDCODE"]).astype(int).tolist())

    cmfd_path = resolve_existing_path(cfg.cmfd_path, f"{cfg.key} CMFD")
    pet_path = resolve_existing_path(cfg.pet_candidates, f"{cfg.key} GLEAM PET")
    qobs_path = resolve_existing_path(cfg.qobs_path, f"{cfg.key} QOBS")
    routing_path = resolve_existing_path(cfg.routing_path, f"{cfg.key} routing")

    log(f"[{cfg.key}] CMFD={cmfd_path}")
    cmfd = parse_date_col(read_csv_any(cmfd_path), f"{cfg.key} CMFD")
    cmfd = cmfd[(cmfd["Date"] >= START_DATE) & (cmfd["Date"] <= END_DATE)].copy()
    cmfd = aggregate_cmfd_daily(cmfd)

    log(f"[{cfg.key}] PET={pet_path}")
    gleam = parse_date_col(read_csv_any(pet_path), f"{cfg.key} GLEAM PET")
    gleam = gleam[(gleam["Date"] >= START_DATE) & (gleam["Date"] <= END_DATE)].copy()
    gleam = gleam.groupby("Date", as_index=False).mean(numeric_only=True)

    log(f"[{cfg.key}] Qobs={qobs_path}")
    qobs = parse_date_col(read_csv_any(qobs_path), f"{cfg.key} Qobs")
    qobs = qobs[(qobs["Date"] >= START_DATE) & (qobs["Date"] <= END_DATE)].copy()
    qcols_low = {str(c).strip().lower(): c for c in qobs.columns}
    qcol = None
    for cand in ["q", "discharge", "flow", "streamflow", "qobs", "q_m3s", "qobs_m3s", "径流", "流量"]:
        if cand.lower() in qcols_low:
            qcol = qcols_low[cand.lower()]
            break
    if qcol is None:
        non_date = [c for c in qobs.columns if c != "Date"]
        if not non_date:
            raise ValueError(f"{cfg.key}: Qobs table has no discharge column.")
        qcol = non_date[0]
    qobs = qobs.rename(columns={qcol: "qobs_m3s"})[["Date", "qobs_m3s"]]
    qobs["qobs_m3s"] = pd.to_numeric(qobs["qobs_m3s"], errors="coerce")
    qobs = qobs.groupby("Date", as_index=False).mean(numeric_only=True)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    qobs = pd.DataFrame({"Date": dates}).merge(qobs, on="Date", how="left")

    pre_map = get_prefixed_ids(cmfd.columns, ["PRE_", "PRCP_", "P_"])
    temp_map = get_prefixed_ids(cmfd.columns, ["TEMP_", "TMEAN_", "TMP_", "T_"])
    pet_map = get_prefixed_ids(gleam.columns, ["PET_", "EPM_", "E_", "PETMEAN_"])
    if not pre_map or not temp_map or not pet_map:
        raise ValueError(f"{cfg.key}: cannot find required PRE_/TEMP_/PET_ wide columns.")

    common = set(static_ids) & list_ids_from_prefixed_map(pre_map) & list_ids_from_prefixed_map(temp_map) & list_ids_from_prefixed_map(pet_map)
    if not common:
        raise ValueError(f"{cfg.key}: no common GRIDCODE across static, PRE, TEMP and PET tables.")

    routing_edges = read_routing_table(routing_path)
    outlet_gridcode = int(cfg.outlet_gridcode) if cfg.outlet_gridcode is not None else infer_outlet_gridcode(sorted(common), routing_edges)
    basin_ids = select_upstream_common_ids(sorted(common), routing_edges, outlet_gridcode)

    pre_cols = [pre_map[i] for i in basin_ids]
    temp_cols = [temp_map[i] for i in basin_ids]
    pet_cols = [pet_map[i] for i in basin_ids]
    cmfd_pre = _reindex_daily_numeric(cmfd, dates, pre_cols, fill_precip=True)
    cmfd_temp = _reindex_daily_numeric(cmfd, dates, temp_cols, fill_precip=False)
    gleam_pet = _reindex_daily_numeric(gleam, dates, pet_cols, fill_precip=False)

    def stack_cols(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
        return np.stack([pd.to_numeric(df[c], errors="coerce").fillna(0.0).values for c in cols], axis=1).astype(np.float32)

    pre = np.maximum(stack_cols(cmfd_pre, pre_cols), 0.0) * float(PRE_SCALE)
    temp = stack_cols(cmfd_temp, temp_cols)
    pet = np.maximum(stack_cols(gleam_pet, pet_cols), 0.0)
    if np.nanmean(temp) > 100.0:
        log(f"[{cfg.key}] Temperature appears to be Kelvin. Converting to Celsius.")
        temp = temp - 273.15

    static_df = static_df[static_df["GRIDCODE"].isin(basin_ids)].copy().sort_values("GRIDCODE").reset_index(drop=True)
    area_km2 = safe_num(static_df["area_km2"]).values.astype(np.float32)
    if not np.all(np.isfinite(area_km2)) or np.any(area_km2 <= 0):
        raise ValueError(f"{cfg.key}: invalid area_km2 after unit conversion.")
    monthly = build_monthly_climate(dates, pre, temp, pet)

    log(f"[{cfg.key}] selected subbasins={len(basin_ids)}, outlet={outlet_gridcode}, area={area_km2.sum():.2f} km2")
    log(f"[{cfg.key}] mean P={np.nanmean(pre):.3f} mm/d, PET={np.nanmean(pet):.3f} mm/d, T={np.nanmean(temp):.3f} C")

    return ForcingPack(cfg, basin_index, dates, basin_ids, static_df, qobs, area_km2, pre, temp, pet, monthly, routing_edges, outlet_gridcode, cfg.outlet_name)

# ============================================================
# Metrics
# ============================================================
def nse_np(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    m = np.isfinite(obs) & np.isfinite(sim)
    if m.sum() < 2:
        return float("nan")
    o, s = obs[m], sim[m]
    den = np.sum((o - o.mean()) ** 2)
    return float("nan") if den <= 0 else float(1.0 - np.sum((s - o) ** 2) / den)


def kge_np(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    m = np.isfinite(obs) & np.isfinite(sim)
    if m.sum() < 2:
        return float("nan")
    o, s = obs[m], sim[m]
    r = np.corrcoef(o, s)[0, 1] if len(o) > 1 else np.nan
    alpha = np.std(s) / (np.std(o) + 1.0e-12)
    beta = np.mean(s) / (np.mean(o) + 1.0e-12)
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def rmse_np(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    m = np.isfinite(obs) & np.isfinite(sim)
    return float("nan") if m.sum() < 1 else float(np.sqrt(np.mean((sim[m] - obs[m]) ** 2)))


def mae_np(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    m = np.isfinite(obs) & np.isfinite(sim)
    return float("nan") if m.sum() < 1 else float(np.mean(np.abs(sim[m] - obs[m])))


def pbias_np(obs, sim) -> float:
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    m = np.isfinite(obs) & np.isfinite(sim)
    if m.sum() < 1:
        return float("nan")
    return float(100.0 * np.sum(sim[m] - obs[m]) / (np.sum(obs[m]) + 1.0e-12))

# ============================================================
# Differentiable LSTM-HBV model components
# ============================================================
def bound(z: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(z)


def inv_bound(x: float, lo: float, hi: float) -> float:
    y = min(max((x - lo) / (hi - lo), 1.0e-5), 1.0 - 1.0e-5)
    return math.log(y / (1.0 - y))


def _finite_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=hi, neginf=lo).clamp(lo, hi)


STATIC_FEATURES = [
    "log_area_n", "elev_mean_n", "relief_n", "slope_mean_n", "slope_p90_n", "twi_mean_n", "fa_mean_n", "falog_mean_n",
    "veg_frac_n", "forest_n", "grassland_n", "cropland_n", "snowice_frac_n", "glacier_frac_n", "impervious_frac_n",
    "barren_frac_n", "rock_frac_n", "thin_frac_n", "loose_frac_n", "wet_frac_n", "ndvi_mean_n", "ndvi_amp_n", "ndvi_trend_n",
]

PARAM_BOUNDS = {
    "cmax": (0.0, 7.0),
    "tt": (-3.5, 3.5),
    "tr": (0.35, 5.0),
    "scf": (0.65, 1.45),
    "ddf": (0.25, 8.5),
    "melt_amp": (0.0, 0.9),
    "p_corr": (0.55, 1.25),
    "pet_corr": (0.70, 2.10),
    "fc": (120.0, 2600.0),
    "beta": (0.6, 8.0),
    "beta_amp": (0.0, 0.35),
    "lp": (0.20, 1.00),
    "et_exp": (0.45, 4.5),
    "et_amp": (0.0, 0.35),
    "direct_frac": (0.00, 0.45),
    "uzl": (0.0, 100.0),
    "k0": (0.03, 0.95),
    "k1": (0.01, 0.55),
    "kperc": (0.001, 0.25),
    "k2": (0.0003, 0.12),
    "route_tau": (0.50, 6.0),
    "route_x": (0.0, 0.46),
}

PARAM_DEFAULTS = {
    "cmax": 1.5,
    "tt": 0.0,
    "tr": 1.6,
    "scf": 1.0,
    "ddf": 3.2,
    "melt_amp": 0.18,
    "p_corr": 0.92,
    "pet_corr": 1.05,
    "fc": 850.0,
    "beta": 2.6,
    "beta_amp": 0.12,
    "lp": 0.70,
    "et_exp": 1.4,
    "et_amp": 0.10,
    "direct_frac": 0.06,
    "uzl": 25.0,
    "k0": 0.35,
    "k1": 0.12,
    "kperc": 0.035,
    "k2": 0.012,
    "route_tau": 1.35,
    "route_x": 0.08,
}


class SharedLSTMParameterLearner(nn.Module):
    def __init__(self, static_dim: int, monthly_dim: int, hidden_size: int, n_basins: int, basin_embed_dim: int):
        super().__init__()
        self.names = list(PARAM_BOUNDS.keys())
        self.basin_embedding = nn.Embedding(n_basins, basin_embed_dim)
        seq_input_dim = static_dim + monthly_dim + basin_embed_dim
        head_static_dim = static_dim + basin_embed_dim
        self.lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=hidden_size,
            num_layers=LSTM_NUM_LAYERS,
            dropout=LSTM_DROPOUT if LSTM_NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size + head_static_dim),
            nn.Linear(hidden_size + head_static_dim, max(48, hidden_size)),
            nn.SiLU(),
            nn.Linear(max(48, hidden_size), len(self.names)),
        )
        self._init_prior()

    def _init_prior(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.basin_embedding.weight, mean=0.0, std=0.02)
            last = self.head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            for i, name in enumerate(self.names):
                lo, hi = PARAM_BOUNDS[name]
                last.bias[i] = inv_bound(PARAM_DEFAULTS[name], lo, hi)

    def forward(self, static_x: torch.Tensor, monthly_x: torch.Tensor, basin_index: int) -> Dict[str, torch.Tensor]:
        n = static_x.shape[0]
        bidx = torch.full((n,), int(basin_index), dtype=torch.long, device=static_x.device)
        bemb = self.basin_embedding(bidx)
        s_aug = torch.cat([static_x, bemb], dim=-1)
        s_rep = s_aug.unsqueeze(1).expand(-1, monthly_x.shape[1], -1)
        seq = torch.cat([monthly_x, s_rep], dim=-1)
        out, _ = self.lstm(seq)
        z = self.head(torch.cat([out[:, -1, :], s_aug], dim=-1))
        params: Dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.names):
            lo, hi = PARAM_BOUNDS[name]
            params[name] = bound(z[:, i], lo, hi)
        return params


class BasinRuntime:
    def __init__(self, forc: ForcingPack, device: torch.device):
        self.forc = forc
        self.device_obj = device
        self.key = forc.cfg.key
        self.basin_index = int(forc.basin_index)
        self.basin_ids = list(forc.basin_ids)
        self.static_df = forc.static_df.copy()
        self.nbas = len(self.basin_ids)
        self.nt = len(forc.dates)
        self.outlet_gridcode = int(forc.outlet_gridcode)
        self.outlet_name = str(forc.outlet_name)
        self.routing = build_routing_topology(self.basin_ids, forc.routing_edges, self.outlet_gridcode)
        self.outlet_index = int(self.routing.outlet_index)

        self.route_levels = [torch.tensor(level, dtype=torch.long, device=device) for level in self.routing.topo_levels]
        self.route_level_downstreams = [torch.tensor([int(self.routing.downstream_index[i]) for i in level], dtype=torch.long, device=device) for level in self.routing.topo_levels]
        self.route_level_valid_pos: List[torch.Tensor] = []
        self.route_level_valid_down: List[torch.Tensor] = []
        for down in self.route_level_downstreams:
            pos = torch.where(down >= 0)[0]
            self.route_level_valid_pos.append(pos)
            self.route_level_valid_down.append(down.index_select(0, pos) if int(pos.numel()) > 0 else down[:0])

        static_np = self.static_df[STATIC_FEATURES].values.astype(np.float32)
        monthly_np = forc.monthly_climate.astype(np.float32)
        self.static_x = torch.tensor(static_np, dtype=DTYPE, device=device)
        self.monthly_x = torch.tensor(monthly_np, dtype=DTYPE, device=device)
        self.pre = torch.tensor(forc.pre, dtype=DTYPE, device=device)
        self.temp = torch.tensor(forc.temp, dtype=DTYPE, device=device)
        self.pet = torch.tensor(forc.pet, dtype=DTYPE, device=device)
        self.area_km2 = torch.tensor(forc.area_km2, dtype=DTYPE, device=device)
        self.veg_frac = torch.tensor(forc.static_df["veg_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.forest = torch.tensor(forc.static_df["forest"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.impervious = torch.tensor(forc.static_df["impervious_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.snowice = torch.tensor(forc.static_df["snowice_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.rock_frac = torch.tensor(forc.static_df["rock_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.thin_frac = torch.tensor(forc.static_df["thin_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.slope_n = torch.tensor(forc.static_df["slope_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.twi_n = torch.tensor(forc.static_df["twi_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        # Regime gates: hydrologically interpretable, static, bounded controls. They do not add
        # black-box freedom; they condition the HBV flux partitioning on subbasin physiography.
        elev_n = torch.tensor(forc.static_df["elev_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        wet_n = torch.tensor(forc.static_df["wet_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.snow_gate = (0.25 + 1.45 * self.snowice + 0.45 * elev_n).clamp(0.0, 1.0)
        self.fast_gate = (0.15 + 0.55 * self.slope_n + 0.30 * self.rock_frac + 0.20 * self.thin_frac + 0.15 * self.impervious).clamp(0.0, 1.0)
        self.deep_gate = (0.15 + 0.55 * self.twi_n + 0.25 * self.veg_frac + 0.20 * wet_n).clamp(0.0, 1.0)
        log(f"[{self.key}] topology nodes={self.nbas}, reaches={self.routing.n_reaches}, levels={self.routing.n_levels}, outlet={self.outlet_gridcode}")

    def routing_topology_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "GRIDCODE": self.basin_ids,
            "downstream_GRIDCODE": self.routing.downstream_gridcode,
            "topo_level": self.routing.topo_level_of_node,
            "is_outlet": [int(g) == int(self.outlet_gridcode) for g in self.basin_ids],
            "basin_key": self.key,
        })


class MultiBasinLSTMHBVModel(nn.Module):
    def __init__(self, forcings: Sequence[ForcingPack], device: torch.device):
        super().__init__()
        self.device_obj = device
        self.runtimes = [BasinRuntime(f, device) for f in forcings]
        static_dim = len(STATIC_FEATURES)
        monthly_dim = int(forcings[0].monthly_climate.shape[-1])
        self.param_learner = SharedLSTMParameterLearner(static_dim, monthly_dim, LSTM_HIDDEN_SIZE, len(forcings), BASIN_EMBED_DIM).to(device)

    def _mc_coefficients(self, p: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = 1.0
        k = p["route_tau"].clamp_min(0.5001)
        x_raw = p["route_x"].clamp(0.0, 0.46)
        x_upper_c0 = (0.5 * dt / (k + EPS)) * 0.98
        x_upper_c2 = (1.0 - 0.5 * dt / (k + EPS)) * 0.98
        x_max = torch.minimum(torch.full_like(k, 0.46), torch.minimum(x_upper_c0, x_upper_c2).clamp_min(0.0))
        x = torch.minimum(x_raw, x_max)
        den = k * (1.0 - x) + 0.5 * dt + EPS
        c0 = (0.5 * dt - k * x) / den
        c1 = (0.5 * dt + k * x) / den
        c2 = (k * (1.0 - x) - 0.5 * dt) / den
        c0 = c0.clamp_min(0.0)
        c1 = c1.clamp_min(0.0)
        c2 = c2.clamp_min(0.0)
        s = c0 + c1 + c2 + EPS
        return k, x, c0 / s, c1 / s, c2 / s

    def get_params(self, rt: BasinRuntime) -> Dict[str, torch.Tensor]:
        p = self.param_learner(rt.static_x, rt.monthly_x, rt.basin_index)
        _, x_eff, c0, c1, c2 = self._mc_coefficients(p)
        p["route_x_effective"] = x_eff
        p["route_c0"] = c0
        p["route_c1"] = c1
        p["route_c2"] = c2
        return p

    def forward_basin_range(self, basin_index: int, start_idx: int, end_idx: int, warmup_idx: Optional[int] = None, return_diag: bool = False) -> Dict[str, torch.Tensor]:
        rt = self.runtimes[int(basin_index)]
        if warmup_idx is None:
            warmup_idx = start_idx
        warmup_idx = max(0, int(warmup_idx))
        start_idx = int(start_idx)
        end_idx = int(end_idx)
        if end_idx < start_idx:
            raise ValueError("end_idx must be >= start_idx")

        p = self.get_params(rt)
        k, route_x, c0, c1, c2 = self._mc_coefficients(p)
        n = rt.nbas
        device = rt.device_obj

        canopy = torch.zeros(n, dtype=DTYPE, device=device)
        snow = 35.0 * (0.15 + 1.85 * rt.snowice)
        soil = 0.55 * p["fc"]
        upper = torch.zeros(n, dtype=DTYPE, device=device)
        lower = 0.25 * p["fc"]
        route_in_prev = torch.zeros(n, dtype=DTYPE, device=device)
        route_out_prev = torch.zeros(n, dtype=DTYPE, device=device)

        qsim: List[torch.Tensor] = []
        if return_diag:
            raw_p_mean: List[torch.Tensor] = []
            corr_p_mean: List[torch.Tensor] = []
            pet_mean: List[torch.Tensor] = []
            aet_mean: List[torch.Tensor] = []
            snow_melt_mean: List[torch.Tensor] = []
            recharge_mean: List[torch.Tensor] = []
            qquick_mean: List[torch.Tensor] = []
            qbase_mean: List[torch.Tensor] = []
            snowpack_mean: List[torch.Tensor] = []
            soil_mean: List[torch.Tensor] = []
            qdepth_mean: List[torch.Tensor] = []
            route_storage: List[torch.Tensor] = []
        area_sum = torch.sum(rt.area_km2) + EPS
        w = rt.area_km2 / area_sum

        for t in range(warmup_idx, end_idx + 1):
            pr_raw = rt.pre[t].clamp_min(0.0)
            ta = rt.temp[t]
            pet_raw = rt.pet[t].clamp_min(0.0)
            doy = float((t % 365) + 1)
            season_scalar = math.sin(2.0 * math.pi * (doy - 80.0) / 365.25)
            season = (1.0 + p["melt_amp"] * season_scalar).clamp_min(0.20)
            beta_eff = (p["beta"] * (1.0 + p["beta_amp"] * season_scalar)).clamp(0.35, 9.0)
            et_exp_eff = (p["et_exp"] * (1.0 - p["et_amp"] * season_scalar)).clamp(0.35, 5.0)

            pr = pr_raw * p["p_corr"]
            pet = pet_raw * p["pet_corr"]
            snow_frac = torch.sigmoid((p["tt"] - ta) / (p["tr"] + EPS))
            psnow = pr * snow_frac * p["scf"]
            prain = pr * (1.0 - snow_frac)

            ccap = p["cmax"] * (0.25 + 1.20 * rt.veg_frac + 0.35 * rt.forest).clamp(0.10, 2.0)
            intercept = torch.minimum(prain, torch.clamp(ccap - canopy, min=0.0))
            canopy = _finite_clamp(canopy + intercept, 0.0, 200.0)
            ecan = torch.minimum(canopy, pet * (0.10 + 0.55 * rt.veg_frac).clamp(0.04, 0.80))
            canopy = _finite_clamp(canopy - ecan, 0.0, 200.0)
            through = prain - intercept
            pet_left = torch.clamp(pet - ecan, min=0.0)

            snow = _finite_clamp(snow + psnow, 0.0, 5000.0)
            posT = torch.clamp(ta - p["tt"], min=0.0)
            melt_pot = p["ddf"] * season * posT * (0.85 + 0.30 * rt.snow_gate)
            snow_melt = torch.minimum(snow, melt_pot)
            snow = _finite_clamp(snow - snow_melt, 0.0, 5000.0)

            liquid = through + snow_melt
            sat = (soil / (p["fc"] + EPS)).clamp(0.0, 2.0)
            # HESS-safe regional HBV extension: frozen-soil and physiographic gates constrain runoff partitioning.
            frozen_gate = (torch.sigmoid((-ta + 0.5) / 2.0) * rt.snow_gate).clamp(0.0, 1.0)
            imperv_boost = (0.02 + 0.75 * rt.impervious + 0.15 * rt.rock_frac + 0.10 * rt.thin_frac).clamp(0.0, 0.75)
            saturation_excess = torch.pow(sat.clamp(0.0, 1.0), 2.0)
            direct_fraction = (p["direct_frac"] + imperv_boost + 0.14 * rt.fast_gate + 0.12 * frozen_gate + 0.10 * saturation_excess).clamp(0.0, 0.88)
            q_direct = liquid * direct_fraction
            water_to_soil = liquid - q_direct

            recharge_frac = torch.pow(sat.clamp(0.0, 1.0), beta_eff) * (1.0 - 0.55 * frozen_gate).clamp(0.08, 1.0)
            recharge = water_to_soil * recharge_frac
            soil = _finite_clamp(soil + water_to_soil - recharge, 0.0, 6000.0)
            overflow = torch.clamp(soil - p["fc"], min=0.0)
            soil = _finite_clamp(soil - overflow, 0.0, 6000.0)

            rel_et = (soil / (p["lp"] * p["fc"] + EPS)).clamp(0.0, 1.2)
            et_red = torch.pow(rel_et.clamp(0.0, 1.0), et_exp_eff)
            veg_boost = (0.55 + 0.55 * rt.veg_frac + 0.18 * rt.forest).clamp(0.35, 1.35)
            esoil = torch.minimum(soil, pet_left * et_red * veg_boost)
            soil = _finite_clamp(soil - esoil, 0.0, 6000.0)
            aet = ecan + esoil

            upper = _finite_clamp(upper + recharge + overflow + q_direct, 0.0, 8000.0)
            q0 = torch.minimum(upper, p["k0"] * (0.70 + 0.60 * rt.fast_gate) * torch.clamp(upper - p["uzl"], min=0.0))
            upper = _finite_clamp(upper - q0, 0.0, 8000.0)
            qperc = torch.minimum(upper, p["kperc"] * (0.60 + 0.80 * rt.deep_gate) * upper)
            upper = _finite_clamp(upper - qperc, 0.0, 8000.0)
            q1 = torch.minimum(upper, p["k1"] * (0.70 + 0.45 * rt.fast_gate) * upper)
            upper = _finite_clamp(upper - q1, 0.0, 8000.0)
            lower = _finite_clamp(lower + qperc, 0.0, 8000.0)
            q2 = torch.minimum(lower, p["k2"] * (0.65 + 0.70 * rt.deep_gate) * lower)
            lower = _finite_clamp(lower - q2, 0.0, 8000.0)

            qquick = q0 + q1
            qbase = q2
            qdepth = qquick + qbase
            local_m3_day = torch.nan_to_num(qdepth * rt.area_km2 * MM_KM2_TO_M3, nan=0.0, posinf=1.0e12, neginf=0.0).clamp(0.0, 1.0e12)

            node_in = local_m3_day
            route_in_now = torch.zeros(n, dtype=DTYPE, device=device)
            route_out_now = torch.zeros(n, dtype=DTYPE, device=device)
            for idx, valid_pos, valid_down in zip(rt.route_levels, rt.route_level_valid_pos, rt.route_level_valid_down):
                in_t = node_in.index_select(0, idx)
                out_t = (
                    c0.index_select(0, idx) * in_t
                    + c1.index_select(0, idx) * route_in_prev.index_select(0, idx)
                    + c2.index_select(0, idx) * route_out_prev.index_select(0, idx)
                )
                route_in_now = route_in_now.index_copy(0, idx, in_t)
                route_out_now = route_out_now.index_copy(0, idx, out_t)
                if int(valid_pos.numel()) > 0:
                    node_in = node_in.index_add(0, valid_down, out_t.index_select(0, valid_pos))

            route_in_prev = torch.nan_to_num(route_in_now, nan=0.0, posinf=1.0e12, neginf=0.0).clamp(0.0, 1.0e12)
            route_out_prev = torch.nan_to_num(route_out_now, nan=0.0, posinf=1.0e12, neginf=0.0).clamp(0.0, 1.0e12)

            if t >= start_idx:
                qsim.append((route_out_now[rt.outlet_index] / SECONDS_PER_DAY).reshape(1))
                if return_diag:
                    raw_p_mean.append(torch.sum(pr_raw * w).reshape(1))
                    corr_p_mean.append(torch.sum(pr * w).reshape(1))
                    pet_mean.append(torch.sum(pet * w).reshape(1))
                    aet_mean.append(torch.sum(aet * w).reshape(1))
                    snow_melt_mean.append(torch.sum(snow_melt * w).reshape(1))
                    recharge_mean.append(torch.sum(recharge * w).reshape(1))
                    qquick_mean.append(torch.sum(qquick * w).reshape(1))
                    qbase_mean.append(torch.sum(qbase * w).reshape(1))
                    snowpack_mean.append(torch.sum(snow * w).reshape(1))
                    soil_mean.append(torch.sum(soil * w).reshape(1))
                    qdepth_mean.append(torch.sum(qdepth * w).reshape(1))
                    storage = k * (route_x * route_in_prev + (1.0 - route_x) * route_out_prev)
                    route_storage.append(torch.sum(storage).reshape(1))

        out = {
            "qsim_m3s": torch.cat(qsim, dim=0),
            "params": p,
            "route_tau": k,
            "route_x_effective": route_x,
            "route_c0": c0,
            "route_c1": c1,
            "route_c2": c2,
        }
        if return_diag:
            out.update({
                "raw_p_mean_mm_d": torch.cat(raw_p_mean, dim=0),
                "corr_p_mean_mm_d": torch.cat(corr_p_mean, dim=0),
                "pet_mean_mm_d": torch.cat(pet_mean, dim=0),
                "aet_mean_mm_d": torch.cat(aet_mean, dim=0),
                "snow_melt_mean_mm_d": torch.cat(snow_melt_mean, dim=0),
                "recharge_mean_mm_d": torch.cat(recharge_mean, dim=0),
                "quickflow_mean_mm_d": torch.cat(qquick_mean, dim=0),
                "baseflow_mean_mm_d": torch.cat(qbase_mean, dim=0),
                "snowpack_mean_mm": torch.cat(snowpack_mean, dim=0),
                "soil_water_mean_mm": torch.cat(soil_mean, dim=0),
                "qdepth_before_route_mean_mm_d": torch.cat(qdepth_mean, dim=0),
                "route_storage_m3": torch.cat(route_storage, dim=0),
            })
        return out

# ============================================================
# Loss and evaluation
# ============================================================
def torch_kge_loss(obs: torch.Tensor, sim: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    om = obs.mean()
    sm = sim.mean()
    oa = obs - om
    sa = sim - sm
    r = torch.sum(oa * sa) / (torch.sqrt(torch.sum(oa ** 2) * torch.sum(sa ** 2)) + EPS)
    alpha = torch.std(sim, unbiased=False) / (torch.std(obs, unbiased=False) + EPS)
    beta = sm / (om + EPS)
    dist = torch.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2 + EPS)
    return dist, {"kge": 1.0 - dist, "r": r, "alpha": alpha, "beta": beta}


def param_prior_loss(params: Dict[str, torch.Tensor]) -> torch.Tensor:
    losses = []
    for name, default in PARAM_DEFAULTS.items():
        if name not in params:
            continue
        x = params[name]
        if default > 0 and name not in {"tt"}:
            losses.append(torch.mean((torch.log(x + EPS) - math.log(default)) ** 2))
        else:
            lo, hi = PARAM_BOUNDS[name]
            losses.append(torch.mean(((x - default) / max(hi - lo, 1.0)) ** 2))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, dtype=DTYPE, device=next(iter(params.values())).device)


def calc_train_loss(qsim: torch.Tensor, qobs_seg: torch.Tensor, params: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
    qsim = torch.nan_to_num(qsim, nan=0.0, posinf=1.0e7, neginf=0.0)
    mask = torch.isfinite(qobs_seg) & torch.isfinite(qsim)
    valid_n = int(mask.sum().item())
    if valid_n < MIN_VALID_OBS_PER_CHUNK:
        dummy = torch.sum(qsim * 0.0)
        return dummy, {"loss": float("nan"), "skip_chunk": 1.0, "valid_n": float(valid_n)}
    sim = qsim[mask].clamp_min(0.0)
    obs = qobs_seg[mask].clamp_min(0.0)
    kge_dist, kc = torch_kge_loss(obs, sim)
    nse_loss = torch.mean((sim - obs) ** 2) / (torch.mean((obs - obs.mean()) ** 2) + EPS)
    log_obs = torch.log1p(obs)
    log_sim = torch.log1p(sim)
    log_loss = torch.mean((log_sim - log_obs) ** 2) / (torch.mean((log_obs - log_obs.mean()) ** 2) + EPS)
    bias_loss = torch.log((sim.mean() + EPS) / (obs.mean() + EPS)) ** 2
    q80 = torch.quantile(obs.detach(), 0.80)
    q20 = torch.quantile(obs.detach(), 0.20)
    high = obs >= q80
    low = obs <= q20
    high_loss = torch.tensor(0.0, dtype=DTYPE, device=sim.device)
    low_loss = torch.tensor(0.0, dtype=DTYPE, device=sim.device)
    if int(high.sum()) > 5:
        high_loss = torch.log((sim[high].mean() + EPS) / (obs[high].mean() + EPS)) ** 2
    if int(low.sum()) > 5:
        lo = torch.log1p(obs[low])
        ls = torch.log1p(sim[low])
        low_loss = torch.mean((ls - lo) ** 2) / (torch.mean((lo - lo.mean()) ** 2) + EPS)
    prior = param_prior_loss(params)
    forcing_prior = torch.mean((torch.log(params["p_corr"] + EPS) - math.log(PARAM_DEFAULTS["p_corr"])) ** 2)
    forcing_prior = forcing_prior + torch.mean((torch.log(params["pet_corr"] + EPS) - math.log(PARAM_DEFAULTS["pet_corr"])) ** 2)
    route_prior = torch.mean((torch.log(params["route_tau"] + EPS) - math.log(PARAM_DEFAULTS["route_tau"])) ** 2) + torch.mean((params["route_x"] - PARAM_DEFAULTS["route_x"]) ** 2)
    loss = (
        W_KGE * kge_dist
        + W_NSE * nse_loss
        + W_LOG * log_loss
        + W_BIAS * bias_loss
        + W_HIGH * high_loss
        + W_LOW * low_loss
        + W_PARAM_PRIOR * prior
        + W_MASS * forcing_prior
        + W_ROUTE_PRIOR * route_prior
    )
    comps = {
        "loss": float(loss.detach().cpu()),
        "kge": float(kc["kge"].detach().cpu()),
        "nse_loss": float(nse_loss.detach().cpu()),
        "log_loss": float(log_loss.detach().cpu()),
        "mean_ratio": float((sim.mean() / (obs.mean() + EPS)).detach().cpu()),
        "p_corr_mean": float(params["p_corr"].mean().detach().cpu()),
        "pet_corr_mean": float(params["pet_corr"].mean().detach().cpu()),
        "fc_mean": float(params["fc"].mean().detach().cpu()),
        "beta_mean": float(params["beta"].mean().detach().cpu()),
        "beta_amp_mean": float(params["beta_amp"].mean().detach().cpu()),
        "ddf_mean": float(params["ddf"].mean().detach().cpu()),
        "k0_mean": float(params["k0"].mean().detach().cpu()),
        "k1_mean": float(params["k1"].mean().detach().cpu()),
        "k2_mean": float(params["k2"].mean().detach().cpu()),
        "route_tau_mean": float(params["route_tau"].mean().detach().cpu()),
        "route_x_mean": float(params["route_x"].mean().detach().cpu()),
        "skip_chunk": 0.0,
        "valid_n": float(valid_n),
    }
    return loss, comps


def period_indices(dates: pd.DatetimeIndex, start: str, end: str) -> Tuple[int, int]:
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    idx = np.where(mask)[0]
    if len(idx) == 0:
        raise ValueError(f"No dates for period {start} -> {end}")
    return int(idx[0]), int(idx[-1])


def compute_metrics_for_period(name: str, dates: pd.DatetimeIndex, qobs: np.ndarray, qsim: np.ndarray, start: str, end: str) -> Dict[str, float | int | str]:
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)) & np.isfinite(qobs) & np.isfinite(qsim)
    o = qobs[mask]
    s = qsim[mask]
    return {
        "period": name,
        "start": start,
        "end": end,
        "N_valid_days": int(mask.sum()),
        "NSE": nse_np(o, s),
        "KGE": kge_np(o, s),
        "Pearson_R": float(np.corrcoef(o, s)[0, 1]) if len(o) > 1 else float("nan"),
        "RMSE_m3s": rmse_np(o, s),
        "MAE_m3s": mae_np(o, s),
        "PBIAS_percent": pbias_np(o, s),
        "Qobs_mean_m3s": float(np.nanmean(o)) if len(o) else float("nan"),
        "Qsim_mean_m3s": float(np.nanmean(s)) if len(s) else float("nan"),
        "Qsim_Qobs_mean_ratio": float(np.nanmean(s) / (np.nanmean(o) + 1.0e-12)) if len(o) else float("nan"),
    }


def validation_score(metrics: Dict[str, float | int | str]) -> float:
    kge = float(metrics.get("KGE", np.nan))
    nse = float(metrics.get("NSE", np.nan))
    r = float(metrics.get("Pearson_R", np.nan))
    pb = abs(float(metrics.get("PBIAS_percent", np.nan)))
    vals = [kge, nse, r, pb]
    if any(not np.isfinite(v) for v in vals):
        return -1.0e9
    return 0.45 * kge + 0.35 * nse + 0.15 * r - 0.05 * min(pb, 100.0) / 100.0


def evaluate_model_period(model: MultiBasinLSTMHBVModel, basin_index: int, start: str, end: str, device: torch.device) -> Tuple[Dict[str, float | int | str], np.ndarray]:
    rt = model.runtimes[int(basin_index)]
    forc = rt.forc
    sidx, eidx = period_indices(forc.dates, start, end)
    widx = max(0, sidx - EVAL_WARMUP_DAYS)
    qobs_full = forc.qobs["qobs_m3s"].values.astype(np.float32)
    with torch.no_grad():
        out = model.forward_basin_range(basin_index, sidx, eidx, widx, return_diag=False)
    qsim = out["qsim_m3s"].detach().cpu().numpy().astype(float)
    qobs = qobs_full[sidx:eidx + 1]
    met = compute_metrics_for_period("validation", forc.dates[sidx:eidx + 1], qobs, qsim, start, end)
    met["basin_key"] = forc.cfg.key
    met["basin_name"] = forc.cfg.display_name
    return met, qsim

# ============================================================
# Training
# ============================================================
def make_train_year_chunks(dates: pd.DatetimeIndex) -> List[Tuple[int, int, int]]:
    chunks: List[Tuple[int, int, int]] = []
    for y in range(pd.Timestamp(CAL_START).year, pd.Timestamp(CAL_END).year + 1):
        mask = (dates.year == y) & (dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END))
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        sidx, eidx = int(idx[0]), int(idx[-1])
        widx = max(0, sidx - LOCAL_WARMUP_DAYS)
        chunks.append((widx, sidx, eidx))
    if not chunks:
        raise RuntimeError("No calibration chunks found.")
    return chunks


def build_training_chunks(forcings: Sequence[ForcingPack]) -> List[List[Tuple[int, int, int, int]]]:
    out: List[List[Tuple[int, int, int, int]]] = []
    for bi, forc in enumerate(forcings):
        chunks0 = make_train_year_chunks(forc.dates)
        qobs_np = forc.qobs["qobs_m3s"].values.astype(np.float32)
        chunks: List[Tuple[int, int, int, int]] = []
        dropped = []
        for widx, sidx, eidx in chunks0:
            valid_n = int(np.isfinite(qobs_np[sidx:eidx + 1]).sum())
            if valid_n >= MIN_VALID_OBS_PER_CHUNK:
                chunks.append((bi, widx, sidx, eidx))
            else:
                dropped.append((int(forc.dates[sidx].year), valid_n))
        if not chunks:
            if STRICT_CHUNK_VALIDATION:
                raise RuntimeError(f"{forc.cfg.key}: no training chunks with at least {MIN_VALID_OBS_PER_CHUNK} valid observations. Dropped={dropped}")
            chunks = [(bi, w, s, e) for w, s, e in chunks0]
        if dropped:
            log(f"[{forc.cfg.key}] [WARN] dropped sparse-observation chunks: {dropped}")
        out.append(chunks)
    return out


def select_epoch_chunks(basin_chunks: List[List[Tuple[int, int, int, int]]], epoch: int, total: int) -> List[Tuple[int, int, int, int]]:
    selected: List[Tuple[int, int, int, int]] = []
    nb = len(basin_chunks)
    for j in range(total):
        bi = j % nb
        seq = basin_chunks[bi]
        idx = (epoch * max(1, total // nb) + j // nb) % len(seq)
        selected.append(seq[idx])
    return selected


def train_model(forcings: Sequence[ForcingPack], device: torch.device) -> Tuple[MultiBasinLSTMHBVModel, pd.DataFrame]:
    qobs_tensors = [torch.tensor(f.qobs["qobs_m3s"].values.astype(np.float32), dtype=DTYPE, device=device) for f in forcings]
    model = MultiBasinLSTMHBVModel(forcings, device=device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=1.0e-4, threshold_mode="abs", cooldown=0, min_lr=MIN_LR
    )
    basin_chunks = build_training_chunks(forcings)
    for bi, chunks in enumerate(basin_chunks):
        log(f"[{forcings[bi].cfg.key}] training chunks={len(chunks)}")

    latest_path = os.path.join(CHECKPOINT_DIR, "latest.pt")
    global_best_path = os.path.join(CHECKPOINT_DIR, "global_best.pt")
    history_path = os.path.join(CHECKPOINT_DIR, "training_history_checkpoint.csv")
    history_rows: List[dict] = []
    start_epoch = 0
    global_best_score = -1.0e18
    global_best_state: Optional[Dict[str, torch.Tensor]] = None
    global_best_epoch = -1
    early_stop_best_score = -1.0e18
    no_improve_blocks = 0
    early_stopped = False

    if RESUME and os.path.exists(latest_path):
        try:
            ckpt = torch_load_checkpoint(latest_path, device)
            if ckpt.get("model_version") != MODEL_VERSION:
                raise RuntimeError(f"incompatible model_version={ckpt.get('model_version')}")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            global_best_score = float(ckpt.get("global_best_score", global_best_score))
            global_best_epoch = int(ckpt.get("global_best_epoch", global_best_epoch))
            early_stop_best_score = float(ckpt.get("early_stop_best_score", global_best_score))
            no_improve_blocks = int(ckpt.get("no_improve_blocks", 0))
            log(f"[RESUME] latest checkpoint loaded; start_epoch={start_epoch + 1}, global_best_score={global_best_score:.5f}, no_improve_blocks={no_improve_blocks}")
        except Exception as e:
            log(f"[WARN] Failed to resume latest checkpoint: {e}; starting fresh.")
            start_epoch = 0

    if RESUME and os.path.exists(global_best_path):
        try:
            g = torch_load_checkpoint(global_best_path, device)
            if g.get("model_version") == MODEL_VERSION:
                global_best_score = float(g.get("global_best_score", global_best_score))
                global_best_epoch = int(g.get("epoch", global_best_epoch))
                global_best_state = g.get("model", None)
                early_stop_best_score = max(early_stop_best_score, global_best_score)
                log(f"[RESUME] global best loaded; epoch={global_best_epoch + 1}, score={global_best_score:.5f}")
        except Exception as e:
            log(f"[WARN] Failed to load global best: {e}")

    if RESUME and os.path.exists(history_path):
        try:
            history_rows = pd.read_csv(history_path).to_dict("records")
        except Exception:
            history_rows = []

    block_best_state: Optional[Dict[str, torch.Tensor]] = None
    block_best_loss = float("inf")
    block_best_epoch = -1

    log(
        f"Training started: epochs={EPOCHS}, basins={len(forcings)}, block_size={BLOCK_SIZE}, "
        f"chunks/epoch={TRAIN_CHUNKS_PER_EPOCH}, optimizer=AdamW+ReduceLROnPlateau, "
        f"early_stop={EARLY_STOPPING}, patience_blocks={EARLY_STOP_PATIENCE}, {cuda_mem()}"
    )

    for epoch in range(start_epoch, EPOCHS):
        if stop_requested():
            log("[STOP] STOP_REQUESTED.flag detected before epoch; saving checkpoint and exiting training loop.")
            break
        model.train()
        selected = select_epoch_chunks(basin_chunks, epoch, TRAIN_CHUNKS_PER_EPOCH)
        epoch_losses: List[float] = []
        last_comps: Dict[str, float] = {}
        basin_loss_sum: Dict[str, float] = {f.cfg.key: 0.0 for f in forcings}
        basin_loss_n: Dict[str, int] = {f.cfg.key: 0 for f in forcings}
        epoch_start_time = time.time()
        optimizer.zero_grad(set_to_none=True)
        for ci, (bi, widx, sidx, eidx) in enumerate(selected):
            if stop_requested():
                log("[STOP] STOP_REQUESTED.flag detected inside epoch.")
                break
            out = model.forward_basin_range(bi, sidx, eidx, widx, return_diag=False)
            qobs_seg = qobs_tensors[bi][sidx:eidx + 1]
            loss, comps = calc_train_loss(out["qsim_m3s"], qobs_seg, out["params"])
            bkey = forcings[bi].cfg.key
            if comps.get("skip_chunk", 0.0) >= 0.5:
                log(f"[WARN] Skipping chunk basin={bkey} epoch={epoch + 1} chunk={ci + 1} valid_n={comps.get('valid_n', float('nan'))}")
                continue
            if not torch.isfinite(loss):
                if STRICT_CHUNK_VALIDATION:
                    raise FloatingPointError(f"Non-finite loss at basin={bkey}, epoch={epoch + 1}, chunk={ci + 1}: {comps}")
                log(f"[WARN] Non-finite loss; skipping basin={bkey}, epoch={epoch + 1}, chunk={ci + 1}: {comps}")
                continue
            (loss / float(max(len(selected), 1))).backward()
            val_loss = float(loss.detach().cpu())
            epoch_losses.append(val_loss)
            basin_loss_sum[bkey] += val_loss
            basin_loss_n[bkey] += 1
            last_comps = comps
        if len(epoch_losses) == 0:
            raise RuntimeError(f"All chunks skipped at epoch {epoch + 1}; check Qobs coverage and model stability.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        for _p in model.parameters():
            if _p.grad is not None:
                _p.grad = torch.nan_to_num(_p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
        if avg_loss < block_best_loss:
            block_best_loss = avg_loss
            block_best_state = state_dict_cpu(model)
            block_best_epoch = epoch

        row = {
            "epoch": epoch + 1,
            "train_loss": avg_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "block_id": int(epoch // BLOCK_SIZE + 1),
            "block_best_epoch": int(block_best_epoch + 1),
            "elapsed_sec": float(time.time() - epoch_start_time),
            "model_version": MODEL_VERSION,
        }
        for f in forcings:
            k = f.cfg.key
            row[f"train_loss_{k}"] = basin_loss_sum[k] / max(1, basin_loss_n[k]) if basin_loss_n[k] else np.nan
            row[f"chunks_{k}"] = basin_loss_n[k]
        row.update(last_comps)
        history_rows.append(row)

        should_block_check = ((epoch + 1) % BLOCK_SIZE == 0) or (epoch + 1 == EPOCHS) or stop_requested()
        if should_block_check:
            current_state = state_dict_cpu(model)
            if block_best_state is not None:
                model.load_state_dict(block_best_state)
            model.eval()
            val_rows = []
            scores = []
            for bi, _ in enumerate(forcings):
                met, _ = evaluate_model_period(model, bi, VAL_START, VAL_END, device)
                met["period"] = "validation"
                val_rows.append(met)
                scores.append(validation_score(met))
            score = float(np.mean(scores)) if scores else -1.0e9
            scheduler.step(score)
            is_best = score > global_best_score
            improved_for_early_stop = score > (early_stop_best_score + EARLY_STOP_MIN_DELTA)
            if is_best:
                global_best_score = score
                global_best_state = state_dict_cpu(model)
                global_best_epoch = block_best_epoch
                atomic_torch_save({
                    "model_version": MODEL_VERSION,
                    "epoch": global_best_epoch,
                    "model": global_best_state,
                    "global_best_score": global_best_score,
                    "early_stop_best_score": max(early_stop_best_score, score),
                    "validation_metrics": val_rows,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }, global_best_path)
            if improved_for_early_stop:
                early_stop_best_score = score
                no_improve_blocks = 0
            elif EARLY_STOPPING and (epoch + 1) >= EARLY_STOP_START_EPOCH:
                no_improve_blocks += 1
            else:
                no_improve_blocks = 0
            should_early_stop = (
                EARLY_STOPPING
                and (epoch + 1) >= EARLY_STOP_START_EPOCH
                and no_improve_blocks >= max(1, EARLY_STOP_PATIENCE)
                and not stop_requested()
            )
            model.load_state_dict(current_state)
            if history_rows:
                history_rows[-1].update({
                    "validation_score_mean": float(score),
                    "no_improve_blocks": int(no_improve_blocks),
                    "early_stop_best_score": float(early_stop_best_score),
                    "early_stopping_enabled": int(bool(EARLY_STOPPING)),
                })
                for met in val_rows:
                    bkey = str(met["basin_key"])
                    history_rows[-1][f"validation_NSE_{bkey}"] = float(met.get("NSE", float("nan")))
                    history_rows[-1][f"validation_KGE_{bkey}"] = float(met.get("KGE", float("nan")))
                    history_rows[-1][f"validation_PBIAS_percent_{bkey}"] = float(met.get("PBIAS_percent", float("nan")))
            payload = {
                "model_version": MODEL_VERSION,
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "global_best_score": global_best_score,
                "global_best_epoch": global_best_epoch,
                "early_stop_best_score": early_stop_best_score,
                "no_improve_blocks": no_improve_blocks,
                "early_stopping": EARLY_STOPPING,
                "early_stop_patience_blocks": EARLY_STOP_PATIENCE,
                "early_stop_min_delta": EARLY_STOP_MIN_DELTA,
                "early_stop_start_epoch": EARLY_STOP_START_EPOCH,
                "block_best_loss": block_best_loss,
                "block_best_epoch": block_best_epoch,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            atomic_torch_save(payload, latest_path)
            if KEEP_EPOCH_CHECKPOINTS:
                atomic_torch_save(payload, os.path.join(CHECKPOINT_DIR, f"epoch_{epoch + 1:04d}.pt"))
            try:
                pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding="utf-8-sig")
            except Exception as e:
                log(f"[WARN] Failed to write history checkpoint: {e}")
            val_msg = ", ".join([f"{m['basin_key']}:NSE={m['NSE']:.3f},KGE={m['KGE']:.3f}" for m in val_rows])
            log(
                f"[BLOCK] epoch={epoch + 1}/{EPOCHS}, block_best_epoch={block_best_epoch + 1}, "
                f"train_loss={avg_loss:.4f}, val_score_mean={score:.5f}, {val_msg}, "
                f"lr={optimizer.param_groups[0]['lr']:.2e}, global_best_epoch={global_best_epoch + 1}, "
                f"no_improve_blocks={no_improve_blocks}, {cuda_mem()}"
            )
            write_status(f"RUNNING epoch={epoch + 1}/{EPOCHS} train_loss={avg_loss:.6f} val_score_mean={score:.6f} best={global_best_score:.6f} no_improve_blocks={no_improve_blocks}")
            block_best_state = None
            block_best_loss = float("inf")
            block_best_epoch = -1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if should_early_stop:
                early_stopped = True
                log(f"[EARLY_STOP] stopped at epoch {epoch + 1}; validation score did not improve by >= {EARLY_STOP_MIN_DELTA} for {no_improve_blocks} block evaluations. Best epoch={global_best_epoch + 1}, best_score={global_best_score:.5f}.")
                write_status(f"EARLY_STOPPED epoch={epoch + 1}/{EPOCHS} best_epoch={global_best_epoch + 1} best_score={global_best_score:.6f}")
                break
        elif (epoch == 0) or ((epoch + 1) % 10 == 0):
            log(
                f"epoch={epoch + 1:04d}/{EPOCHS}, train_loss={avg_loss:.4f}, "
                f"mean_ratio={last_comps.get('mean_ratio', float('nan')):.3f}, "
                f"p_corr={last_comps.get('p_corr_mean', float('nan')):.3f}, fc={last_comps.get('fc_mean', float('nan')):.1f}, "
                f"ddf={last_comps.get('ddf_mean', float('nan')):.2f}, lr={optimizer.param_groups[0]['lr']:.2e}"
            )

    final_model = MultiBasinLSTMHBVModel(forcings, device=device).to(device)
    if global_best_state is None and os.path.exists(global_best_path):
        g = torch_load_checkpoint(global_best_path, device)
        global_best_state = g.get("model", None)
        global_best_score = float(g.get("global_best_score", global_best_score))
        global_best_epoch = int(g.get("epoch", global_best_epoch))
    if global_best_state is None:
        log("[WARN] No global best found; using current model state.")
        global_best_state = state_dict_cpu(model)
        global_best_epoch = EPOCHS - 1
    final_model.load_state_dict(global_best_state)
    hist = pd.DataFrame(history_rows)
    log(f"Best validation-selected epoch={global_best_epoch + 1}, score={global_best_score:.5f}, early_stopped={early_stopped}, no_improve_blocks={no_improve_blocks}")
    return final_model, hist

# ============================================================
# Outputs
# ============================================================
def tensor_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def save_outputs(model: MultiBasinLSTMHBVModel, forcings: Sequence[ForcingPack], hist: pd.DataFrame, device: torch.device) -> None:
    log("Running final continuous three-basin LSTM-HBV-DAG-MCRouting simulation with diagnostics...")
    model.eval()
    hist.to_csv(os.path.join(OUT_DIR, "training_history.csv"), index=False, encoding="utf-8-sig")
    all_metrics = []
    summary = {
        "model_version": MODEL_VERSION,
        "date_range": f"{START_DATE} -> {END_DATE}",
        "periods": {
            "calibration": [CAL_START, CAL_END],
            "validation": [VAL_START, VAL_END],
            "test": [TEST_START, TEST_END],
        },
        "basins": [],
        "epochs_configured": EPOCHS,
        "block_size_epochs": BLOCK_SIZE,
        "early_stopping": EARLY_STOPPING,
        "early_stop_patience_blocks": EARLY_STOP_PATIENCE,
        "train_chunks_per_epoch": TRAIN_CHUNKS_PER_EPOCH,
        "local_warmup_days": LOCAL_WARMUP_DAYS,
        "lstm_hidden_size": LSTM_HIDDEN_SIZE,
        "basin_embed_dim": BASIN_EMBED_DIM,
        "optimizer": "AdamW + ReduceLROnPlateau(block mean validation score)",
        "mechanism_core": "shared_lstm_parameterized_regime_gated_differentiable_hbv",
        "routing_method": "fully_differentiable_DAG_MCRouting",
    }

    for bi, forc in enumerate(forcings):
        rt = model.runtimes[bi]
        bdir = os.path.join(OUT_DIR, forc.cfg.key)
        ensure_dir(bdir)
        with torch.no_grad():
            out = model.forward_basin_range(bi, 0, len(forc.dates) - 1, 0, return_diag=True)
        qsim = tensor_np(out["qsim_m3s"]).astype(float)
        qobs = forc.qobs["qobs_m3s"].values.astype(float)
        dates = forc.dates
        eval_df = pd.DataFrame({"Date": dates, "Qobs": qobs, "Qsim_LSTM_HBV_DAG_MCRouting": qsim, "basin_key": forc.cfg.key})
        eval_df.to_csv(os.path.join(bdir, f"qsim_qobs_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

        params = pd.DataFrame({"GRIDCODE": forc.basin_ids, "basin_key": forc.cfg.key})
        for name, val in out["params"].items():
            if val.ndim == 1 and val.shape[0] == len(forc.basin_ids):
                params[name] = tensor_np(val)
        params.to_csv(os.path.join(bdir, f"subbasin_parameters_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

        routing_df = rt.routing_topology_dataframe()
        routing_df["route_tau_days"] = tensor_np(out["route_tau"])
        routing_df["route_x_effective"] = tensor_np(out["route_x_effective"])
        routing_df["mc_C0"] = tensor_np(out["route_c0"])
        routing_df["mc_C1"] = tensor_np(out["route_c1"])
        routing_df["mc_C2"] = tensor_np(out["route_c2"])
        routing_df.to_csv(os.path.join(bdir, f"routing_topology_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame(rt.routing.used_edges, columns=["from", "to"]).to_csv(os.path.join(bdir, f"routing_edges_used_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

        diag = pd.DataFrame({
            "Date": dates,
            "raw_p_mean_mm_d": tensor_np(out["raw_p_mean_mm_d"]),
            "corr_p_mean_mm_d": tensor_np(out["corr_p_mean_mm_d"]),
            "pet_mean_mm_d": tensor_np(out["pet_mean_mm_d"]),
            "aet_mean_mm_d": tensor_np(out["aet_mean_mm_d"]),
            "snow_melt_mean_mm_d": tensor_np(out["snow_melt_mean_mm_d"]),
            "recharge_mean_mm_d": tensor_np(out["recharge_mean_mm_d"]),
            "quickflow_mean_mm_d": tensor_np(out["quickflow_mean_mm_d"]),
            "baseflow_mean_mm_d": tensor_np(out["baseflow_mean_mm_d"]),
            "snowpack_mean_mm": tensor_np(out["snowpack_mean_mm"]),
            "soil_water_mean_mm": tensor_np(out["soil_water_mean_mm"]),
            "qdepth_before_route_mean_mm_d": tensor_np(out["qdepth_before_route_mean_mm_d"]),
            "route_storage_m3": tensor_np(out["route_storage_m3"]),
        })
        diag.to_csv(os.path.join(bdir, f"water_balance_daily_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        diag[["Date", "snowpack_mean_mm", "soil_water_mean_mm"]].to_csv(os.path.join(bdir, f"hbv_storage_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

        periods = {"calibration": (CAL_START, CAL_END), "validation": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}
        for period_name, (s, e) in periods.items():
            met = compute_metrics_for_period(period_name, dates, qobs, qsim, s, e)
            met["model_name"] = "ThreeBasin-LSTM-HBV-DAG-MCRouting"
            met["model_type"] = "cooperative_differentiable_hbv_ai"
            met["basin_key"] = forc.cfg.key
            met["basin_name"] = forc.cfg.display_name
            met["station"] = forc.outlet_name
            all_metrics.append(met)

        basin_summary = {
            "basin_key": forc.cfg.key,
            "basin_name": forc.cfg.display_name,
            "outlet_name": forc.outlet_name,
            "outlet_gridcode": int(forc.outlet_gridcode),
            "common_subbasins_used": len(forc.basin_ids),
            "routing_reaches_used": int(rt.routing.n_reaches),
            "routing_topology_levels": int(rt.routing.n_levels),
            "total_area_km2": float(np.sum(forc.area_km2)),
            "mean_snow_melt_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "snow_melt_mean_mm_d"].mean()),
            "mean_quickflow_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "quickflow_mean_mm_d"].mean()),
            "mean_baseflow_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "baseflow_mean_mm_d"].mean()),
            "route_tau_mean_days": float(params["route_tau"].mean()),
            "route_x_effective_mean": float(routing_df["route_x_effective"].mean()),
        }
        summary["basins"].append(basin_summary)
        if PLOT_OUTPUTS:
            try:
                make_basin_plots(bdir, forc.cfg.key, eval_df, diag, hist)
            except Exception as e:
                log(f"[{forc.cfg.key}] [WARN] Plotting failed: {e}")

    metrics_df = pd.DataFrame(all_metrics)
    first_cols = ["model_name", "model_type", "basin_key", "basin_name", "station", "period"]
    other_cols = [c for c in metrics_df.columns if c not in first_cols]
    metrics_df = metrics_df[first_cols + other_cols]
    metrics_df.to_csv(os.path.join(OUT_DIR, "metrics_periods_all_basins.csv"), index=False, encoding="utf-8-sig")
    metrics_df.to_csv(os.path.join(OUT_DIR, "metrics_comparison_ready.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "metrics_periods_all_basins.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_df.to_dict("records"), f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        for item in summary["basins"]:
            f.write(f"[{item['basin_key']}] outlet_gridcode: {item['outlet_gridcode']}\n")
        for _, row in metrics_df.iterrows():
            f.write(f"{row['basin_key']}_{row['period']}_NSE: {row['NSE']}\n")
            f.write(f"{row['basin_key']}_{row['period']}_KGE: {row['KGE']}\n")
            f.write(f"{row['basin_key']}_{row['period']}_RMSE_m3s: {row['RMSE_m3s']}\n")
            f.write(f"{row['basin_key']}_{row['period']}_PBIAS_percent: {row['PBIAS_percent']}\n")
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model_state.pt"))

    log("Final metrics:")
    for _, r in metrics_df.iterrows():
        log(f"  {r['basin_key']}-{r['period']}: NSE={r['NSE']:.4f}, KGE={r['KGE']:.4f}, R={r['Pearson_R']:.4f}, RMSE={r['RMSE_m3s']:.2f}, PBIAS={r['PBIAS_percent']:.2f}%")
    log(f"Outputs written to: {OUT_DIR}")


def make_basin_plots(bdir: str, key: str, eval_df: pd.DataFrame, diag: pd.DataFrame, hist: pd.DataFrame) -> None:
    global plt
    if plt is None:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as _plt
        plt = _plt
    if not hist.empty:
        fig, ax1 = plt.subplots(figsize=(9.5, 3.8))
        ax1.plot(hist["epoch"], hist["train_loss"], linewidth=1.0)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Training loss")
        ax2 = ax1.twinx()
        if "lr" in hist.columns:
            ax2.plot(hist["epoch"], hist["lr"], linewidth=0.8, linestyle="--")
            ax2.set_ylabel("Learning rate")
        ax1.set_title(f"Three-basin LSTM-HBV training history ({key})")
        fig.tight_layout()
        fig.savefig(os.path.join(bdir, "loss_lr_history.png"), dpi=220)
        fig.savefig(os.path.join(bdir, "loss_lr_history.pdf"))
        plt.close(fig)

    fig = plt.figure(figsize=(14.5, 4.8))
    plt.plot(eval_df["Date"], eval_df["Qobs"], linewidth=0.9, label="Observed")
    plt.plot(eval_df["Date"], eval_df["Qsim_LSTM_HBV_DAG_MCRouting"], linewidth=0.9, label="Simulated")
    for d in [pd.Timestamp(CAL_END), pd.Timestamp(VAL_END)]:
        plt.axvline(d, linestyle="--", linewidth=0.8)
    plt.ylabel("Discharge (m$^3$ s$^{-1}$)")
    plt.title(f"{key} discharge simulation")
    plt.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(bdir, "qsim_vs_qobs_timeseries.png"), dpi=220)
    plt.savefig(os.path.join(bdir, "qsim_vs_qobs_timeseries.pdf"))
    plt.close(fig)

    obs = eval_df["Qobs"].values.astype(float)
    sim = eval_df["Qsim_LSTM_HBV_DAG_MCRouting"].values.astype(float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    if int(mask.sum()) > 0:
        fig = plt.figure(figsize=(5.2, 5.0))
        plt.scatter(obs[mask], sim[mask], s=4, alpha=0.18)
        lo = float(np.nanmin([obs[mask].min(), sim[mask].min()]))
        hi = float(np.nanmax([obs[mask].max(), sim[mask].max()]))
        plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)
        plt.xlabel("Observed discharge (m$^3$ s$^{-1}$)")
        plt.ylabel("Simulated discharge (m$^3$ s$^{-1}$)")
        plt.title(f"Observed vs simulated ({key})")
        plt.tight_layout()
        plt.savefig(os.path.join(bdir, "qsim_vs_qobs_scatter.png"), dpi=220)
        plt.savefig(os.path.join(bdir, "qsim_vs_qobs_scatter.pdf"))
        plt.close(fig)

        fig = plt.figure(figsize=(6.6, 4.2))
        for label, arr in [("Observed", obs), ("Simulated", sim)]:
            arr = arr[np.isfinite(arr)]
            arr = np.sort(arr)[::-1]
            p = 100.0 * (np.arange(1, len(arr) + 1) / (len(arr) + 1.0))
            plt.plot(p, arr, linewidth=1.0, label=label)
        plt.yscale("log")
        plt.xlabel("Exceedance probability (%)")
        plt.ylabel("Discharge (m$^3$ s$^{-1}$)")
        plt.title(f"Flow duration curve ({key})")
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(bdir, "flow_duration_curve.png"), dpi=220)
        plt.savefig(os.path.join(bdir, "flow_duration_curve.pdf"))
        plt.close(fig)

    fig = plt.figure(figsize=(12.0, 4.0))
    plt.plot(diag["Date"], diag["snow_melt_mean_mm_d"].rolling(30, min_periods=1).mean(), label="snow melt 30d")
    plt.plot(diag["Date"], diag["quickflow_mean_mm_d"].rolling(30, min_periods=1).mean(), label="quickflow 30d")
    plt.plot(diag["Date"], diag["baseflow_mean_mm_d"].rolling(30, min_periods=1).mean(), label="baseflow 30d")
    plt.plot(diag["Date"], diag["qdepth_before_route_mean_mm_d"].rolling(30, min_periods=1).mean(), label="total runoff depth 30d")
    plt.ylabel("mm day$^{-1}$")
    plt.title(f"HBV diagnostics ({key})")
    plt.legend(frameon=False, ncol=4)
    plt.tight_layout()
    plt.savefig(os.path.join(bdir, "hbv_diagnostics.png"), dpi=220)
    plt.savefig(os.path.join(bdir, "hbv_diagnostics.pdf"))
    plt.close(fig)

# ============================================================
# Main
# ============================================================
def main() -> None:
    fresh = not (RESUME and os.path.exists(os.path.join(CHECKPOINT_DIR, "latest.pt")))
    if fresh:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("")
    else:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n[RESUME_LOG] {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    set_seed(SEED)
    configure_torch_runtime()
    device = get_device()
    log(f"Using device={device}, dtype={DTYPE}, torch_threads={torch.get_num_threads()}, {cuda_mem()}")
    log(f"MODEL_VERSION={MODEL_VERSION}")
    log(f"RUN_ROOT={RUN_ROOT}")
    log(f"OUT_DIR={OUT_DIR}")
    log(f"CHECKPOINT_DIR={CHECKPOINT_DIR}")
    log(f"STATUS_DIR={STATUS_DIR}")
    log(f"STOP_FLAG_PATH={STOP_FLAG_PATH}")
    log(f"Periods: calibration={CAL_START}->{CAL_END}, validation={VAL_START}->{VAL_END}, test={TEST_START}->{TEST_END}")
    log(
        f"Training: epochs={EPOCHS}, block_size={BLOCK_SIZE}, chunks/epoch={TRAIN_CHUNKS_PER_EPOCH}, "
        f"warmup={LOCAL_WARMUP_DAYS}, lr={INITIAL_LR}, min_valid_obs_per_chunk={MIN_VALID_OBS_PER_CHUNK}, "
        f"early_stop={EARLY_STOPPING}, patience_blocks={EARLY_STOP_PATIENCE}, min_delta={EARLY_STOP_MIN_DELTA}, "
        f"start_epoch={EARLY_STOP_START_EPOCH}, max_gpu_fraction={MAX_GPU_MEMORY_FRACTION}, plot_outputs={PLOT_OUTPUTS}"
    )
    write_status("RUNNING initializing")
    forcings = [build_forcing_pack(cfg, i) for i, cfg in enumerate(BASIN_CONFIGS)]
    model, hist = train_model(forcings, device)
    save_outputs(model, forcings, hist, device)
    write_status("FINISHED_SUCCESS")
    if CLEAN_LATEST_AFTER_SUCCESS:
        try:
            os.remove(os.path.join(CHECKPOINT_DIR, "latest.pt"))
        except Exception:
            pass
    log("Finished successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ensure_dir(OUT_DIR)
        err = traceback.format_exc()
        with open(os.path.join(OUT_DIR, "run_error.txt"), "w", encoding="utf-8") as f:
            f.write(err)
        write_status("FAILED")
        print(err, file=sys.stderr)
        if KEEP_CONSOLE_OPEN_ON_ERROR:
            try:
                input("\nRun failed. Press Enter to close...")
            except Exception:
                pass
        raise
