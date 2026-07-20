#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TRG-dHBV-DAG-LUCCdyn-GDWres: Tri-basin differentiable LSTM-HBV with annual dynamic CLCD land-cover forcing, Global Dam Watch reservoir controls, and DAG routing.

This transferable edition implements the research-report design: attribute-conditioned regionalized
parameter learning, no basin-ID lookup embedding, sparse dynamic parameter modifiers, a cryosphere
gate that is activated only by snow/ice/glacier evidence, physiographic runoff-regime gates, an
HBV process kernel with quick/intermediate/base responses, topology-aware Muskingum-Cunge routing,
multi-basin balanced validation, and process-consistency regularization. The three Yangtze basins
are treated as a case-study testbed, not as part of the model identity.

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
if os.getenv("ALLOW_KMP_DUPLICATE_RUNTIME", "0").strip().lower() in {"1", "true", "yes", "on"}:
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
import urllib.error
import urllib.parse
import urllib.request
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
try:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
except Exception:
    pass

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

MODEL_VERSION = "trg_dhbv_dag_v8_dynamic_clcd_lucc_gdw_albers_hybrid_fixed"

# ============================================================
# Runtime controls
# ============================================================
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = str(REPOSITORY_ROOT / "runs" / "yangtze_m2_dynamic_lucc_gdw")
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
TOKEN_DIM = int(os.getenv("TOKEN_DIM", "8"))
PROTOTYPE_COUNT = int(os.getenv("PROTOTYPE_COUNT", "4"))
STATIC_ENCODER_HIDDEN = int(os.getenv("STATIC_ENCODER_HIDDEN", "64"))
BASIN_EMBED_DIM = TOKEN_DIM  # retained only for legacy checkpoint/report compatibility; no basin-ID lookup is used.
INITIAL_LR = float(os.getenv("LEARNING_RATE", "0.006"))
MIN_LR = float(os.getenv("MIN_LR", "1.0e-5"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "1.0e-4"))
GRAD_CLIP = float(os.getenv("GRAD_CLIP", "1.0"))
MAX_GPU_MEMORY_FRACTION = float(os.getenv("MAX_GPU_MEMORY_FRACTION", "0.72"))
PLOT_OUTPUTS = os.getenv("PLOT_OUTPUTS", "0").strip().lower() in {"1", "true", "yes", "on"}
BASIN_SCORE_STD_PENALTY = float(os.getenv("BASIN_SCORE_STD_PENALTY", "0.06"))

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
W_GATE_PRIOR = float(os.getenv("W_GATE_PRIOR", "0.006"))

# ============================================================
# Dynamic annual CLCD/LUCC controls
# ============================================================
# Output produced by clcd_subbasin_lucc_fraction_arcpy.py. It should contain basin_key,
# GRIDCODE, year and either cropland..wetland_lu or VALUE_1..VALUE_9 columns.
DYNAMIC_LUCC_PATH = os.getenv(
    "DYNAMIC_LUCC_PATH",
    r"D:/data.etc/GIS/CLCD_subbasin_lucc_fraction/all_basins_clcd_lucc_fraction_yearly_wide.csv",
).replace("\\", "/")
USE_DYNAMIC_LUCC = os.getenv("USE_DYNAMIC_LUCC", "1").strip().lower() not in {"0", "false", "no", "off"}
DYNAMIC_LUCC_REQUIRED = os.getenv("DYNAMIC_LUCC_REQUIRED", "1").strip().lower() not in {"0", "false", "no", "off"}
# "step" = use each annual CLCD map as a step function; "linear" = smooth between annual maps.
DYNAMIC_LUCC_MODE = os.getenv("DYNAMIC_LUCC_MODE", "linear").strip().lower()
# Hydrologically interpretable deterministic modifiers; keep them small and monotone.
DYN_VEG_CMAX_COEF = float(os.getenv("DYN_VEG_CMAX_COEF", "0.30"))
DYN_FOREST_CMAX_COEF = float(os.getenv("DYN_FOREST_CMAX_COEF", "0.20"))
DYN_IMPERV_CMAX_COEF = float(os.getenv("DYN_IMPERV_CMAX_COEF", "0.18"))
DYN_IMPERV_DIRECT_COEF = float(os.getenv("DYN_IMPERV_DIRECT_COEF", "0.35"))
DYN_BARREN_DIRECT_COEF = float(os.getenv("DYN_BARREN_DIRECT_COEF", "0.10"))
DYN_FOREST_DIRECT_COEF = float(os.getenv("DYN_FOREST_DIRECT_COEF", "0.06"))
DYN_WATER_ET_COEF = float(os.getenv("DYN_WATER_ET_COEF", "0.08"))

LUCC_CLASS_COLS = [
    "cropland", "forest", "shrub", "grassland", "water_lu", "snowice_lu", "barren_lu", "impervious_lu", "wetland_lu"
]
LUCC_VALUE_COLS = [f"VALUE_{i}" for i in range(1, 10)]
DYN_LUCC_SUMMARY_FEATURES = [
    "cropland_dyn_mean", "forest_dyn_mean", "water_dyn_mean", "impervious_dyn_mean", "wetland_dyn_mean", "veg_dyn_mean",
    "cropland_dyn_trend", "forest_dyn_trend", "water_dyn_trend", "impervious_dyn_trend", "wetland_dyn_trend", "lucc_change_intensity",
]

# ============================================================
# Global Dam Watch reservoir controls
# ============================================================
# GDW v1.0 core coupling is barrier-point based. The official point table already carries
# reservoir area, capacity, DOR, purpose, and construction-year attributes. Barrier points
# are rebuilt from Long_riv/Lat_riv (WGS84) whenever possible and assigned uniquely to model
# subbasins using: exact point/polygon intersection -> nearest polygon within a metric tolerance.
# This is more robust than requiring reservoir-polygon overlap and explicitly accommodates
# the ~500 m river-network co-registration uncertainty documented for GDW v1.0.
USE_GDW_RESERVOIR = os.getenv("USE_GDW_RESERVOIR", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_RESERVOIR_REQUIRED = os.getenv("GDW_RESERVOIR_REQUIRED", "1").strip().lower() in {"1", "true", "yes", "on"}
GDW_FAIL_IF_ZERO = os.getenv("GDW_FAIL_IF_ZERO", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_ALLOW_ZERO_CACHE = os.getenv("GDW_ALLOW_ZERO_CACHE", "0").strip().lower() in {"1", "true", "yes", "on"}
GDW_REFRESH_CACHE = os.getenv("GDW_REFRESH_CACHE", "0").strip().lower() in {"1", "true", "yes", "on"}
GDW_PREFLIGHT_ONLY = os.getenv("GDW_PREFLIGHT_ONLY", "0").strip().lower() in {"1", "true", "yes", "on"}
GDW_CACHE_SCHEMA = "gdw_albers_hybrid_assignment_v8_20260618"

GDW_ROOT_DIR = os.getenv("GDW_ROOT_DIR", r"D:/data.etc/GDW_v1_0_shp/GDW_v1_0_shp").replace("\\", "/")
GDW_BARRIERS_SHP_PATH = os.getenv("GDW_BARRIERS_SHP_PATH", os.path.join(GDW_ROOT_DIR, "GDW_barriers_v1_0.shp")).replace("\\", "/")
GDW_BARRIERS_TXT_PATH = os.getenv("GDW_BARRIERS_TXT_PATH", os.path.join(GDW_ROOT_DIR, "GDW_barriers_v1_0.txt")).replace("\\", "/")
# Reservoir polygons are retained as an optional audit source; the hydrologic assignment uses
# the representative barrier location because regulation occurs at the dam/barrier node.
GDW_RESERVOIRS_SHP_PATH = os.getenv("GDW_RESERVOIRS_SHP_PATH", os.path.join(GDW_ROOT_DIR, "GDW_reservoirs_v1_0.shp")).replace("\\", "/")
GDW_CACHE_DIR = os.getenv("GDW_CACHE_DIR", r"D:/data.etc/GIS/GDW_reservoir_cache_albers_v8").replace("\\", "/")
GDW_QUALITY_MAX = int(os.getenv("GDW_QUALITY_MAX", "4"))
GDW_USE_YEAR_DYNAMIC_SIGNAL = os.getenv("GDW_USE_YEAR_DYNAMIC_SIGNAL", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_UNKNOWN_YEAR_ACTIVE = os.getenv("GDW_UNKNOWN_YEAR_ACTIVE", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_INCLUDE_POINT_ONLY_BARRIERS = os.getenv("GDW_INCLUDE_POINT_ONLY_BARRIERS", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_USE_LONG_RIV_XY = os.getenv("GDW_USE_LONG_RIV_XY", "1").strip().lower() not in {"0", "false", "no", "off"}
GDW_POINT_TOLERANCE_M = float(os.getenv("GDW_POINT_TOLERANCE_M", "2500"))
GDW_BBOX_PAD_DEG = float(os.getenv("GDW_BBOX_PAD_DEG", "0.08"))
GDW_DISTANCE_CRS = os.getenv("GDW_DISTANCE_CRS", "AUTO").strip() or "AUTO"
GDW_SUBBASIN_CRS_OVERRIDE = os.getenv("GDW_SUBBASIN_CRS_OVERRIDE", "").strip()

# Conservative, differentiable reservoir-operation proxy.
GDW_RES_CAPTURE_COEF = float(os.getenv("GDW_RES_CAPTURE_COEF", "0.35"))
GDW_RES_MAX_CAPTURE_FRAC = float(os.getenv("GDW_RES_MAX_CAPTURE_FRAC", "0.45"))
GDW_RES_RELEASE_RATE = float(os.getenv("GDW_RES_RELEASE_RATE", "0.045"))
GDW_RES_RELEASE_ANOM_COEF = float(os.getenv("GDW_RES_RELEASE_ANOM_COEF", "0.35"))
GDW_RES_MAX_RELEASE_RATE = float(os.getenv("GDW_RES_MAX_RELEASE_RATE", "0.18"))
GDW_RES_EVAP_COEF = float(os.getenv("GDW_RES_EVAP_COEF", "0.00"))
GDW_RES_ROUTE_TAU_BOOST = float(os.getenv("GDW_RES_ROUTE_TAU_BOOST", "0.65"))
GDW_RES_ROUTE_X_BOOST = float(os.getenv("GDW_RES_ROUTE_X_BOOST", "0.15"))

GDW_STATIC_FEATURES = [
    "gdw_barrier_count", "gdw_res_count", "gdw_res_area_km2", "gdw_res_area_frac",
    "gdw_max_intersection_frac", "gdw_cap_mcm_sum", "gdw_dor_pc_max", "gdw_dor_pc_mean",
    "gdw_use_irri_count", "gdw_use_elec_count", "gdw_use_supp_count", "gdw_use_fcon_count",
    "gdw_res_storage_proxy", "gdw_dor_proxy",
]
GDW_STATIC_FEATURE_NORM_COLS = [c + "_n" for c in GDW_STATIC_FEATURES]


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
    subbasin_shp_path: Optional[str] = None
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
        subbasin_shp_path=_env_path("JINSHA_SUBBASIN_SHP_PATH", r"D:/data.etc/YREmomicZone/jinshajiang/GIS/image/js_subbasins.shp"),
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
        subbasin_shp_path=_env_path("JIALING_SUBBASIN_SHP_PATH", r"D:/data.etc/YREmomicZone/jialingjiang/GIS/image/jl_subbasins.shp"),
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
        subbasin_shp_path=_env_path("XIANG_SUBBASIN_SHP_PATH", r"D:/data.etc/YREmomicZone/xiangjiang/GIS/image/xj_subbasins.shp"),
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
    # Build all numeric and normalized fields in two blocks. Repeated frame.insert calls can
    # fragment a pandas DataFrame and emit PerformanceWarning on stderr; Windows PowerShell 5.1
    # may interpret that stderr text as a terminating NativeCommandError when $ErrorActionPreference='Stop'.
    numeric_frame = pd.DataFrame(index=st.index)
    norm_frame = pd.DataFrame(index=st.index)
    for c in numeric_cols:
        vals = safe_num(st[c]) if c in st.columns else pd.Series(np.zeros(len(st)), index=st.index, dtype=float)
        numeric_frame[c] = vals.to_numpy(dtype=float)
        norm_frame[c + "_n"] = minmax01(vals.to_numpy(dtype=float))
    st = st.drop(columns=numeric_cols + [c + "_n" for c in numeric_cols] + ["log_area_n"], errors="ignore")
    st = pd.concat([st, numeric_frame, norm_frame], axis=1)
    st["log_area_n"] = minmax01(np.log1p(np.maximum(st["area_km2"].to_numpy(dtype=float), 0.0)))
    # Dynamic-LUCC and GDW fields are added in their dedicated builders. This avoids duplicate
    # placeholder columns and prevents pandas *_x/*_y merge collisions.
    st = st.copy().sort_values("GRIDCODE").reset_index(drop=True)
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
    lucc_years: np.ndarray
    lucc_frac_yearly: np.ndarray
    lucc_time_i0: np.ndarray
    lucc_time_i1: np.ndarray
    lucc_time_alpha: np.ndarray
    dynamic_lucc_available: bool
    gdw_reservoir_catalog: pd.DataFrame
    gdw_subbasin_reservoir_table: pd.DataFrame
    gdw_daily_reservoir_signal: np.ndarray
    gdw_reservoir_available: bool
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



def _static_lucc_array_from_static_df(static_df: pd.DataFrame, basin_ids: Sequence[int]) -> np.ndarray:
    df = static_df.set_index("GRIDCODE").reindex([int(x) for x in basin_ids])
    vals = []
    for c in LUCC_CLASS_COLS:
        if c in df.columns:
            vals.append(pd.to_numeric(df[c], errors="coerce").fillna(0.0).values)
        else:
            vals.append(np.zeros(len(df), dtype=float))
    arr = np.stack(vals, axis=1).astype(np.float32)
    row_sum = arr.sum(axis=1, keepdims=True)
    bad = row_sum[:, 0] <= 0
    if np.any(~bad):
        arr[~bad] = arr[~bad] / row_sum[~bad]
    if np.any(bad):
        # If no static LUCC exists, assign all pixels to grassland as a benign fallback.
        arr[bad, :] = 0.0
        arr[bad, 3] = 1.0
    return arr


def _resolve_dynamic_lucc_path() -> Optional[str]:
    if not USE_DYNAMIC_LUCC:
        return None
    p = Path(DYNAMIC_LUCC_PATH)
    if p.exists():
        return str(p)
    # Common fallback locations generated by the ArcPy zonal-statistics script.
    candidates = [
        Path("D:/data.etc/GIS/CLCD_subbasin_lucc_fraction/all_basins_clcd_lucc_fraction_yearly_wide.csv"),
        Path("D:/data.etc/GIS/CLCD/clcd_subbasin_lucc_fraction/all_basins_clcd_lucc_fraction_yearly_wide.csv"),
        Path(OUT_DIR) / "all_basins_clcd_lucc_fraction_yearly_wide.csv",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    if DYNAMIC_LUCC_REQUIRED:
        raise FileNotFoundError(
            "Dynamic CLCD/LUCC table not found. Set DYNAMIC_LUCC_PATH to the yearly wide CSV created by "
            f"clcd_subbasin_lucc_fraction_arcpy.py. Tried: {DYNAMIC_LUCC_PATH}"
        )
    log(f"[WARN] Dynamic LUCC disabled because table not found: {DYNAMIC_LUCC_PATH}")
    return None


def _read_dynamic_lucc_yearly(cfg: BasinConfig, static_df: pd.DataFrame, basin_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Read annual CLCD fractions as [n_years, n_subbasins, 9].

    If the table is not available and dynamic LUCC is not required, falls back to a single
    static year built from the existing static LUCC fractions.
    """
    static_arr = _static_lucc_array_from_static_df(static_df, basin_ids)
    path = _resolve_dynamic_lucc_path()
    if path is None:
        return np.asarray([pd.Timestamp(START_DATE).year], dtype=np.int32), static_arr[None, :, :], False

    df = read_csv_any(path)
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if "year" not in df.columns:
        raise ValueError(f"Dynamic LUCC table must contain a 'year' column: {path}")
    id_col = must_find_col(df, ["GRIDCODE", "gridcode", "GridCode", "GRID_CODE", "ID", "id"], "DYNAMIC_LUCC")
    if id_col != "GRIDCODE":
        df = df.rename(columns={id_col: "GRIDCODE"})
    df["GRIDCODE"] = pd.to_numeric(df["GRIDCODE"], errors="coerce").astype("Int64")
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["GRIDCODE", "year"]).copy()
    df["GRIDCODE"] = df["GRIDCODE"].astype(int)
    df["year"] = df["year"].astype(int)

    # Basin filtering is preferred but the function can also work with per-basin files.
    if "basin_key" in df.columns:
        key = cfg.key.lower()
        dff = df[df["basin_key"].astype(str).str.lower().str.strip() == key].copy()
        if dff.empty and "basin_name" in df.columns:
            dff = df[df["basin_name"].astype(str).str.lower().str.contains(key, regex=False, na=False)].copy()
        if not dff.empty:
            df = dff
    # Accept either named CLCD class columns or the original VALUE_1..VALUE_9 schema.
    col_map: Dict[str, str] = {}
    for i, c in enumerate(LUCC_CLASS_COLS, start=1):
        if c in df.columns:
            col_map[c] = c
        elif f"VALUE_{i}" in df.columns:
            col_map[c] = f"VALUE_{i}"
        else:
            # Keep missing classes as zero. This is safer than silently shifting class codes.
            df[c] = 0.0
            col_map[c] = c

    years = np.asarray(sorted(int(y) for y in df["year"].dropna().unique().tolist()), dtype=np.int32)
    if len(years) == 0:
        if DYNAMIC_LUCC_REQUIRED:
            raise ValueError(f"No usable years in dynamic LUCC table for basin={cfg.key}: {path}")
        return np.asarray([pd.Timestamp(START_DATE).year], dtype=np.int32), static_arr[None, :, :], False

    n = len(basin_ids)
    arr = np.full((len(years), n, len(LUCC_CLASS_COLS)), np.nan, dtype=np.float32)
    id_index = [int(x) for x in basin_ids]
    for yi, y in enumerate(years):
        tmp = df[df["year"] == int(y)].set_index("GRIDCODE")
        for ci, c in enumerate(LUCC_CLASS_COLS):
            vals = pd.to_numeric(tmp.reindex(id_index)[col_map[c]], errors="coerce").astype(float).values
            # The ArcPy script writes fractions in 0-1. Accept percentage inputs defensively.
            finite = vals[np.isfinite(vals)]
            if len(finite) and np.nanquantile(finite, 0.95) > 1.5:
                vals = vals / 100.0
            arr[yi, :, ci] = vals.astype(np.float32)

    # Fill gaps along the year dimension and then fall back to static LUCC where needed.
    for j in range(n):
        for ci in range(len(LUCC_CLASS_COLS)):
            s = pd.Series(arr[:, j, ci], index=years, dtype="float64")
            if s.notna().any():
                s = s.interpolate(method="index", limit_direction="both").ffill().bfill()
                arr[:, j, ci] = s.values.astype(np.float32)
            else:
                arr[:, j, ci] = static_arr[j, ci]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
    row_sum = arr.sum(axis=2, keepdims=True)
    good = row_sum[:, :, 0] > 0
    arr[good] = arr[good] / row_sum[good]
    if np.any(~good):
        for yi in range(len(years)):
            bad = ~good[yi]
            arr[yi, bad, :] = static_arr[bad, :]
    log(f"[{cfg.key}] Dynamic CLCD/LUCC loaded: years={int(years[0])}-{int(years[-1])}, n_years={len(years)}, path={path}")
    return years, arr.astype(np.float32), True


def _make_lucc_time_weights(dates: pd.DatetimeIndex, years: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    years = np.asarray(years, dtype=np.int32)
    mode = (mode or "step").lower()
    i0 = np.zeros(len(dates), dtype=np.int64)
    i1 = np.zeros(len(dates), dtype=np.int64)
    alpha = np.zeros(len(dates), dtype=np.float32)
    if len(years) == 1:
        return i0, i1, alpha
    for k, d in enumerate(pd.DatetimeIndex(dates)):
        y = int(d.year)
        if mode in {"linear", "interp", "interpolate"}:
            # Fractional year coordinate with leap-year support.
            year_start = pd.Timestamp(year=y, month=1, day=1)
            year_end = pd.Timestamp(year=y + 1, month=1, day=1)
            yf = y + float((d - year_start).days) / max(float((year_end - year_start).days), 1.0)
            if yf <= float(years[0]):
                lo = hi = 0
                a = 0.0
            elif yf >= float(years[-1]):
                lo = hi = len(years) - 1
                a = 0.0
            else:
                hi = int(np.searchsorted(years.astype(float), yf, side="right"))
                lo = max(0, hi - 1)
                den = float(years[hi] - years[lo])
                a = 0.0 if den <= 0 else float((yf - float(years[lo])) / den)
            i0[k], i1[k], alpha[k] = lo, hi, np.float32(a)
        else:
            idx = int(np.searchsorted(years, y, side="right") - 1)
            idx = max(0, min(idx, len(years) - 1))
            i0[k] = idx
            i1[k] = idx
            alpha[k] = 0.0
    return i0, i1, alpha


def _enrich_static_with_dynamic_lucc(static_df: pd.DataFrame, years: np.ndarray, lucc: np.ndarray) -> pd.DataFrame:
    """Add dynamic LUCC summary/trend features to the static encoder table."""
    out = static_df.copy().reset_index(drop=True)
    if lucc.ndim != 3 or lucc.shape[2] != len(LUCC_CLASS_COLS):
        zeros = pd.DataFrame(
            {**{c: np.zeros(len(out), dtype=float) for c in DYN_LUCC_SUMMARY_FEATURES},
             **{c + "_n": np.zeros(len(out), dtype=float) for c in DYN_LUCC_SUMMARY_FEATURES}},
            index=out.index,
        )
        out = out.drop(columns=list(zeros.columns), errors="ignore")
        return pd.concat([out, zeros], axis=1).copy()
    idx = {c: i for i, c in enumerate(LUCC_CLASS_COLS)}
    mean = lucc.mean(axis=0)  # [N, C]
    if len(years) > 1:
        x = years.astype(np.float32)
        x0 = x - x.mean()
        den = float(np.sum(x0 ** 2)) + 1.0e-12
        trend = np.tensordot(x0, lucc - mean[None, :, :], axes=(0, 0)) / den  # fraction per year
        change_intensity = np.mean(np.sum(np.abs(np.diff(lucc, axis=0)), axis=2), axis=0)
    else:
        trend = np.zeros_like(mean)
        change_intensity = np.zeros(lucc.shape[1], dtype=np.float32)
    veg_mean = (mean[:, idx["cropland"]] + mean[:, idx["forest"]] + mean[:, idx["shrub"]] + mean[:, idx["grassland"]] + mean[:, idx["wetland_lu"]]).clip(0, 1)
    values = {
        "cropland_dyn_mean": mean[:, idx["cropland"]],
        "forest_dyn_mean": mean[:, idx["forest"]],
        "water_dyn_mean": mean[:, idx["water_lu"]],
        "impervious_dyn_mean": mean[:, idx["impervious_lu"]],
        "wetland_dyn_mean": mean[:, idx["wetland_lu"]],
        "veg_dyn_mean": veg_mean,
        "cropland_dyn_trend": trend[:, idx["cropland"]],
        "forest_dyn_trend": trend[:, idx["forest"]],
        "water_dyn_trend": trend[:, idx["water_lu"]],
        "impervious_dyn_trend": trend[:, idx["impervious_lu"]],
        "wetland_dyn_trend": trend[:, idx["wetland_lu"]],
        "lucc_change_intensity": change_intensity,
    }
    raw_cols = {
        c: np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        for c, v in values.items()
    }
    norm_cols = {c + "_n": minmax01(v) for c, v in raw_cols.items()}
    add = pd.DataFrame({**raw_cols, **norm_cols}, index=out.index)
    out = out.drop(columns=list(add.columns), errors="ignore")
    return pd.concat([out, add], axis=1).copy()


# ============================================================
# Global Dam Watch reservoir helpers — Albers-safe point/polygon workflow
# ============================================================
def _gdw_zero_pack(static_df: pd.DataFrame, basin_ids: Sequence[int], dates: pd.DatetimeIndex):
    base = static_df.drop(columns=GDW_STATIC_FEATURES + GDW_STATIC_FEATURE_NORM_COLS, errors="ignore").copy()
    add = pd.DataFrame(
        {**{c: np.zeros(len(base), dtype=float) for c in GDW_STATIC_FEATURES},
         **{c + "_n": np.zeros(len(base), dtype=float) for c in GDW_STATIC_FEATURES}},
        index=base.index,
    )
    out = pd.concat([base, add], axis=1).copy()
    table = pd.DataFrame({"GRIDCODE": [int(x) for x in basin_ids]})
    for c in GDW_STATIC_FEATURES:
        table[c] = 0.0
    return out, pd.DataFrame(), table, np.zeros((len(dates), len(basin_ids)), dtype=np.float32), False


def _gdw_find_gridcode_field(gdf) -> str:
    lower = {str(c).strip().lower(): c for c in gdf.columns}
    for c in ["GRIDCODE", "gridcode", "GridCode", "GRID_CODE", "grid_code", "Subbasin", "subbasin", "BasinID", "basin_id", "ID", "id"]:
        if c in gdf.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    raise ValueError(f"Cannot find a GRIDCODE-like field in subbasin shapefile. Fields={list(gdf.columns)}")


def _gdw_find_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    mp = {str(c).replace("\ufeff", "").strip().lower(): c for c in df.columns}
    for c in candidates:
        hit = mp.get(str(c).strip().lower())
        if hit is not None:
            return hit
    return None


def _gdw_to_numeric(df: pd.DataFrame, col: Optional[str], default: float = 0.0) -> pd.Series:
    if col is None or col not in df.columns:
        return pd.Series(np.full(len(df), default, dtype=float), index=df.index)
    s = pd.to_numeric(df[col], errors="coerce").astype(float)
    return s.replace([-99, -9999, -99.0, -9999.0], np.nan)


def _gdw_purpose_flag(df: pd.DataFrame, field_candidates: Sequence[str], main_use_values: Sequence[str]) -> pd.Series:
    flag = pd.Series(np.zeros(len(df), dtype=float), index=df.index)
    c = _gdw_find_col(df, field_candidates)
    if c is not None:
        txt = df[c].astype(str).str.strip().str.lower()
        valid = ~txt.isin(["", "nan", "none", "-99", "-9999"])
        flag = np.maximum(flag, valid.astype(float))
    mu = _gdw_find_col(df, ["Main_use", "MAIN_USE", "main_use"])
    if mu is not None:
        txt = df[mu].astype(str).str.strip().str.lower()
        vals = {str(v).strip().lower() for v in main_use_values}
        flag = np.maximum(flag, txt.isin(vals).astype(float))
    return pd.Series(flag, index=df.index, dtype=float)


def _gdw_file_signature(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {"path": str(p.resolve()), "exists": True, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def _gdw_shapefile_signature(path: str) -> dict:
    p = Path(path)
    stem = p.with_suffix("")
    return {
        ext: _gdw_file_signature(str(stem.with_suffix(ext)))
        for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg"]
    }


def _gdw_cache_signature(cfg: BasinConfig, shp: str) -> dict:
    return {
        "schema": GDW_CACHE_SCHEMA,
        "basin_key": cfg.key,
        "subbasin": _gdw_shapefile_signature(shp),
        "barriers": _gdw_shapefile_signature(GDW_BARRIERS_SHP_PATH),
        "barriers_txt": _gdw_file_signature(GDW_BARRIERS_TXT_PATH),
        "reservoirs": _gdw_shapefile_signature(GDW_RESERVOIRS_SHP_PATH),
        "quality_max": int(GDW_QUALITY_MAX),
        "point_tolerance_m": float(GDW_POINT_TOLERANCE_M),
        "bbox_pad_deg": float(GDW_BBOX_PAD_DEG),
        "distance_crs": GDW_DISTANCE_CRS,
        "use_long_riv_xy": bool(GDW_USE_LONG_RIV_XY),
        "include_point_only": bool(GDW_INCLUDE_POINT_ONLY_BARRIERS),
        "unknown_year_active": bool(GDW_UNKNOWN_YEAR_ACTIVE),
        "crs_override": _gdw_crs_override_for_basin(cfg),
    }


def _gdw_json_dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def _gdw_bounds(gdf) -> List[float]:
    try:
        return [float(v) for v in gdf.total_bounds]
    except Exception:
        return [float("nan")] * 4


def _gdw_bounds_look_lonlat(bounds: Sequence[float]) -> bool:
    if len(bounds) != 4 or not all(np.isfinite(bounds)):
        return False
    minx, miny, maxx, maxy = [float(v) for v in bounds]
    return -180.5 <= minx <= 180.5 and -180.5 <= maxx <= 180.5 and -90.5 <= miny <= 90.5 and -90.5 <= maxy <= 90.5 and minx < maxx and miny < maxy


def _gdw_bounds_plausible_china(bounds: Sequence[float]) -> bool:
    if len(bounds) != 4 or not all(np.isfinite(bounds)):
        return False
    minx, miny, maxx, maxy = [float(v) for v in bounds]
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    return 70.0 <= cx <= 140.0 and 10.0 <= cy <= 58.0 and 0.0 < (maxx - minx) < 70.0 and 0.0 < (maxy - miny) < 45.0


def _gdw_crs_override_for_basin(cfg: BasinConfig) -> str:
    specific = os.getenv(f"{cfg.key.upper()}_SUBBASIN_CRS_OVERRIDE", "").strip()
    return specific or GDW_SUBBASIN_CRS_OVERRIDE


def _gdw_repair_polygon_geometries(gdf):
    out = gdf.copy()
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    if out.empty:
        return out
    try:
        invalid = ~out.geometry.is_valid
        if bool(invalid.any()):
            try:
                out.loc[invalid, "geometry"] = out.loc[invalid, "geometry"].make_valid()
            except Exception:
                out.loc[invalid, "geometry"] = out.loc[invalid, "geometry"].buffer(0)
    except Exception:
        pass
    return out[out.geometry.notna() & ~out.geometry.is_empty].copy()


def _gdw_crs_is_projected_metre(crs) -> bool:
    try:
        from pyproj import CRS
        obj = CRS.from_user_input(crs)
        if not obj.is_projected:
            return False
        if not obj.axis_info:
            return False
        return all(
            (str(ax.unit_name).lower() in {"metre", "meter", "metres", "meters"})
            or abs(float(ax.unit_conversion_factor) - 1.0) < 1.0e-9
            for ax in obj.axis_info[:2]
        )
    except Exception:
        return False


def _gdw_prepare_subbasins(gpd, cfg: BasinConfig, basin_ids: Optional[Sequence[int]] = None):
    """Read ArcGIS subbasins, preserve valid native Albers CRS, and create WGS84/metric views."""
    shp = str(cfg.subbasin_shp_path or "").replace("\\", "/")
    if not shp or not Path(shp).exists():
        raise FileNotFoundError(f"[{cfg.key}] subbasin shapefile not found: {shp}")
    sub = gpd.read_file(shp)
    raw_crs = str(sub.crs) if sub.crs is not None else None
    raw_bounds = _gdw_bounds(sub)
    id_col = _gdw_find_gridcode_field(sub)
    if id_col != "GRIDCODE":
        sub = sub.rename(columns={id_col: "GRIDCODE"})
    sub["GRIDCODE"] = pd.to_numeric(sub["GRIDCODE"], errors="coerce").astype("Int64")
    sub = sub.dropna(subset=["GRIDCODE"]).copy()
    sub["GRIDCODE"] = sub["GRIDCODE"].astype(int)
    if basin_ids is not None:
        selected_ids = {int(x) for x in basin_ids}
        sub = sub[sub["GRIDCODE"].isin(selected_ids)].copy()
        if sub.empty:
            raise ValueError(f"No selected model GRIDCODE values were found in {shp}. Sample={sorted(selected_ids)[:20]}")
    else:
        selected_ids = set(sub["GRIDCODE"].astype(int).tolist())

    sub = _gdw_repair_polygon_geometries(sub)
    if sub.empty:
        raise ValueError(f"All subbasin geometries are empty/invalid in {shp}")
    sub = sub[["GRIDCODE", "geometry"]].dissolve(by="GRIDCODE", as_index=False)

    override = _gdw_crs_override_for_basin(cfg)
    if override:
        log(f"[GDW] [{cfg.key}] overriding subbasin CRS metadata with {override}")
        sub = sub.set_crs(override, allow_override=True)
    elif sub.crs is None:
        if _gdw_bounds_look_lonlat(raw_bounds):
            log(f"[GDW] [{cfg.key}] missing .prj but coordinates look geographic; assigning EPSG:4326")
            sub = sub.set_crs(4326)
        else:
            raise ValueError(
                f"Subbasin CRS is missing while coordinates are projected ({raw_bounds}). "
                f"The local layers are Albers, so restore the .prj or pass -{cfg.key.capitalize()}SubbasinCrsOverride."
            )

    try:
        from pyproj import CRS
        crs_obj = CRS.from_user_input(sub.crs)
        crs_name = crs_obj.name
        crs_is_projected = bool(crs_obj.is_projected)
        crs_units = [str(ax.unit_name) for ax in crs_obj.axis_info[:2]]
        crs_method = str(getattr(getattr(crs_obj, "coordinate_operation", None), "method_name", ""))
    except Exception as e:
        raise ValueError(f"Unable to parse subbasin CRS for {cfg.key}: {sub.crs}; {e}") from e

    try:
        sub_wgs = sub.to_crs(4326)
    except Exception as e:
        raise ValueError(
            f"Failed to transform {cfg.key} subbasins from their declared CRS to WGS84. "
            f"raw_crs={raw_crs}, effective_crs={sub.crs}, raw_bounds={raw_bounds}. "
            f"For an ArcGIS Albers shapefile, verify that the .prj belongs to this exact .shp. Error={e}"
        ) from e
    sub_wgs = _gdw_repair_polygon_geometries(sub_wgs)
    wgs_bounds = _gdw_bounds(sub_wgs)
    if not _gdw_bounds_plausible_china(wgs_bounds):
        raise ValueError(
            f"Subbasin CRS transformation produced implausible China bounds. "
            f"basin={cfg.key}, raw_crs={raw_crs}, effective_crs={sub.crs}, raw_bounds={raw_bounds}, wgs84_bounds={wgs_bounds}. "
            f"This indicates incorrect CRS metadata, not excessive x/y precision."
        )

    if _gdw_crs_is_projected_metre(sub.crs):
        # The user's three subbasin layers are ArcGIS Albers in metres. Matching in their
        # native CRS avoids an unnecessary second reprojection and preserves polygon topology.
        metric_crs = sub.crs
    elif str(GDW_DISTANCE_CRS).strip().upper() == "AUTO":
        try:
            metric_crs = sub_wgs.estimate_utm_crs()
        except Exception:
            metric_crs = None
        if metric_crs is None:
            metric_crs = "EPSG:6933"
    else:
        metric_crs = GDW_DISTANCE_CRS
    sub_metric = _gdw_repair_polygon_geometries(sub.to_crs(metric_crs))
    sub_metric["subbasin_area_km2_geom"] = sub_metric.geometry.area / 1.0e6
    diag = {
        "subbasin_path": shp,
        "subbasin_raw_crs": raw_crs,
        "subbasin_effective_crs": str(sub.crs),
        "subbasin_crs_name": crs_name,
        "subbasin_crs_method": crs_method,
        "subbasin_crs_is_projected": crs_is_projected,
        "subbasin_crs_axis_units": crs_units,
        "subbasin_override_crs": override or None,
        "subbasin_raw_bounds": raw_bounds,
        "subbasin_wgs84_bounds": wgs_bounds,
        "selected_subbasin_count": int(len(sub_wgs)),
        "selected_id_count": int(len(selected_ids)),
        "metric_crs_used": str(metric_crs),
        "native_albers_or_projected_metre_used_for_matching": bool(str(metric_crs) == str(sub.crs)),
    }
    log(
        f"[GDW] [{cfg.key}] subbasin CRS OK: name={crs_name}, method={crs_method}, "
        f"projected={crs_is_projected}, units={crs_units}, WGS84_bounds={wgs_bounds}, metric_crs={metric_crs}"
    )
    return sub_wgs.reset_index(drop=True), sub_metric.reset_index(drop=True), diag


def _gdw_read_barrier_source(gpd):
    shp_path = Path(GDW_BARRIERS_SHP_PATH)
    txt_path = Path(GDW_BARRIERS_TXT_PATH)
    raw = None
    source_kind = None
    shp_error = None
    if shp_path.exists():
        try:
            raw = gpd.read_file(str(shp_path))
            source_kind = "shapefile"
        except Exception as e:
            shp_error = repr(e)
    if raw is None:
        if not txt_path.exists():
            raise FileNotFoundError(f"Cannot read GDW barrier shapefile ({shp_error}); fallback TXT not found: {txt_path}")
        last = None
        for enc in ["utf-8-sig", "utf-8", "latin1"]:
            try:
                raw = pd.read_csv(txt_path, encoding=enc, low_memory=False)
                source_kind = "txt"
                break
            except Exception as e:
                last = e
        if raw is None:
            raise RuntimeError(f"Failed to read GDW barrier TXT: {last}")
    return raw, source_kind, shp_error


def _gdw_standardize_barriers(gpd):
    raw, source_kind, shp_error = _gdw_read_barrier_source(gpd)
    out = raw.copy()
    id_col = _gdw_find_col(out, ["GDW_ID", "gdw_id", "Gdw_id"])
    if id_col is None:
        raise ValueError(f"GDW barrier table has no GDW_ID. Fields={list(out.columns)}")
    if id_col != "GDW_ID":
        out = out.rename(columns={id_col: "GDW_ID"})
    out["GDW_ID"] = pd.to_numeric(out["GDW_ID"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["GDW_ID"]).copy()
    out["GDW_ID"] = out["GDW_ID"].astype(int)

    qcol = _gdw_find_col(out, ["Quality", "QUALITY", "quality"])
    if qcol is not None:
        q = _gdw_to_numeric(out, qcol, default=3.0).fillna(3.0)
        out = out[q <= float(GDW_QUALITY_MAX)].copy()

    timeline_col = _gdw_find_col(out, ["Timeline", "TIMELINE", "timeline"])
    if timeline_col is not None:
        timeline = out[timeline_col].astype(str).str.strip().str.lower()
        out = out[~timeline.isin(["planned", "under construction"])].copy()

    numeric_specs = {
        "Cap_mcm_num": ["Cap_mcm", "CAP_MCM", "cap_mcm"],
        "Dor_pc_num": ["Dor_pc", "DOR_PC", "dor_pc"],
        "Area_skm_num": ["Area_skm", "AREA_SKM", "area_skm"],
        "Year_dam_num": ["Year_dam", "YEAR_DAM", "year_dam"],
        "Pre_year_num": ["Pre_year", "PRE_YEAR", "pre_year"],
        "Rem_year_num": ["Rem_year", "REM_YEAR", "rem_year"],
    }
    for target, candidates in numeric_specs.items():
        out[target] = _gdw_to_numeric(out, _gdw_find_col(out, candidates), default=np.nan)
    out["Cap_mcm_num"] = out["Cap_mcm_num"].fillna(0.0).clip(lower=0.0)
    out["Dor_pc_num"] = out["Dor_pc_num"].fillna(0.0).clip(lower=0.0, upper=10000.0)
    out["Area_skm_num"] = out["Area_skm_num"].fillna(0.0).clip(lower=0.0)

    start_year = float(pd.Timestamp(START_DATE).year)
    active_default = start_year if GDW_UNKNOWN_YEAR_ACTIVE else float("inf")
    yd = out["Year_dam_num"]
    py = out["Pre_year_num"]
    out["active_year"] = np.where(
        yd.notna() & (yd > 0), yd,
        np.where(py.notna() & (py > 0), np.minimum(py, start_year), active_default),
    ).astype(float)
    out["inactive_year"] = np.where(
        out["Rem_year_num"].notna() & (out["Rem_year_num"] > 0),
        out["Rem_year_num"], np.inf,
    ).astype(float)

    out["gdw_use_irri"] = _gdw_purpose_flag(out, ["Use_irri", "USE_IRRI", "use_irri"], ["Irrigation"])
    out["gdw_use_elec"] = _gdw_purpose_flag(out, ["Use_elec", "USE_ELEC", "use_elec"], ["Hydroelectricity"])
    out["gdw_use_supp"] = _gdw_purpose_flag(out, ["Use_supp", "USE_SUPP", "use_supp"], ["Water supply"])
    out["gdw_use_fcon"] = _gdw_purpose_flag(out, ["Use_fcon", "USE_FCON", "use_fcon"], ["Flood control"])

    poly_src_col = _gdw_find_col(out, ["Poly_src", "POLY_SRC", "poly_src"])
    if poly_src_col is not None:
        poly_txt = out[poly_src_col].astype(str).str.strip().str.lower()
        has_poly = ~poly_txt.isin(["", "nan", "none", "no polygon", "-99", "-9999"])
    else:
        has_poly = pd.Series(False, index=out.index)
    out["has_reservoir"] = (has_poly | (out["Area_skm_num"] > 0) | (out["Cap_mcm_num"] > 0)).astype(float)
    if not GDW_INCLUDE_POINT_ONLY_BARRIERS:
        out = out[out["has_reservoir"] > 0].copy()

    riv_lon_col = _gdw_find_col(out, ["Long_riv", "LONG_RIV", "long_riv"])
    riv_lat_col = _gdw_find_col(out, ["Lat_riv", "LAT_RIV", "lat_riv"])
    dam_lon_col = _gdw_find_col(out, ["Long_dam", "LONG_DAM", "long_dam"])
    dam_lat_col = _gdw_find_col(out, ["Lat_dam", "LAT_DAM", "lat_dam"])
    riv_lon = _gdw_to_numeric(out, riv_lon_col, default=np.nan)
    riv_lat = _gdw_to_numeric(out, riv_lat_col, default=np.nan)
    dam_lon = _gdw_to_numeric(out, dam_lon_col, default=np.nan)
    dam_lat = _gdw_to_numeric(out, dam_lat_col, default=np.nan)
    valid_riv = riv_lon.between(-180.0, 180.0) & riv_lat.between(-90.0, 90.0)
    valid_dam = dam_lon.between(-180.0, 180.0) & dam_lat.between(-90.0, 90.0)
    if not GDW_USE_LONG_RIV_XY:
        valid_riv[:] = False

    geom_wgs = None
    if hasattr(raw, "geometry") and "geometry" in raw:
        try:
            geom_src = raw.loc[out.index].copy()
            if geom_src.crs is None and _gdw_bounds_look_lonlat(_gdw_bounds(geom_src)):
                geom_src = geom_src.set_crs(4326)
            if geom_src.crs is not None:
                geom_wgs = geom_src.to_crs(4326).geometry
        except Exception:
            geom_wgs = None

    geometry = pd.Series([None] * len(out), index=out.index, dtype=object)
    geometry_source = pd.Series(["missing"] * len(out), index=out.index, dtype=object)
    if bool(valid_riv.any()):
        geometry.loc[valid_riv] = list(gpd.points_from_xy(riv_lon.loc[valid_riv], riv_lat.loc[valid_riv]))
        geometry_source.loc[valid_riv] = "Long_riv/Lat_riv"
    use_dam = geometry.isna() & valid_dam
    if bool(use_dam.any()):
        geometry.loc[use_dam] = list(gpd.points_from_xy(dam_lon.loc[use_dam], dam_lat.loc[use_dam]))
        geometry_source.loc[use_dam] = "Long_dam/Lat_dam"
    if geom_wgs is not None:
        missing = geometry.isna()
        geometry.loc[missing] = geom_wgs.reindex(out.index).loc[missing]
        geometry_source.loc[missing & geometry.notna()] = "shapefile_geometry"

    out["geometry_source"] = geometry_source
    out = gpd.GeoDataFrame(out, geometry=gpd.GeoSeries(geometry, index=out.index, crs=4326), crs=4326)
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()
    out = out.drop_duplicates("GDW_ID", keep="first").reset_index(drop=True)
    diag = {
        "barrier_source_kind": source_kind,
        "barrier_shapefile_error": shp_error,
        "barrier_rows_after_filters": int(len(out)),
        "barrier_long_riv_lat_riv_count": int((out["geometry_source"] == "Long_riv/Lat_riv").sum()),
        "barrier_long_dam_lat_dam_count": int((out["geometry_source"] == "Long_dam/Lat_dam").sum()),
        "barrier_shapefile_geometry_count": int((out["geometry_source"] == "shapefile_geometry").sum()),
        "barrier_wgs84_bounds": _gdw_bounds(out),
    }
    return out, diag


def _gdw_standardize_reservoirs(gpd):
    path = Path(GDW_RESERVOIRS_SHP_PATH)
    if not path.exists():
        return gpd.GeoDataFrame(columns=["GDW_ID", "geometry"], geometry="geometry", crs=4326), {
            "reservoir_polygon_source_exists": False,
            "reservoir_polygon_count": 0,
        }
    try:
        res = gpd.read_file(str(path))
    except Exception as e:
        raise RuntimeError(f"Failed to read GDW reservoir polygons: {path}; {e}") from e
    id_col = _gdw_find_col(res, ["GDW_ID", "gdw_id", "Gdw_id"])
    if id_col is None:
        raise ValueError(f"GDW reservoir polygon table has no GDW_ID. Fields={list(res.columns)}")
    if id_col != "GDW_ID":
        res = res.rename(columns={id_col: "GDW_ID"})
    res["GDW_ID"] = pd.to_numeric(res["GDW_ID"], errors="coerce").astype("Int64")
    res = res.dropna(subset=["GDW_ID"]).copy()
    res["GDW_ID"] = res["GDW_ID"].astype(int)
    qcol = _gdw_find_col(res, ["Quality", "QUALITY", "quality"])
    if qcol is not None:
        q = _gdw_to_numeric(res, qcol, default=3.0).fillna(3.0)
        res = res[q <= float(GDW_QUALITY_MAX)].copy()
    raw_bounds = _gdw_bounds(res)
    if res.crs is None:
        if _gdw_bounds_look_lonlat(raw_bounds):
            res = res.set_crs(4326)
        else:
            raise ValueError(f"GDW reservoir polygons have no CRS and bounds are not lon/lat: {raw_bounds}")
    res = _gdw_repair_polygon_geometries(res.to_crs(4326))
    res = res[["GDW_ID", "geometry"]].drop_duplicates("GDW_ID").reset_index(drop=True)
    return res, {
        "reservoir_polygon_source_exists": True,
        "reservoir_polygon_count": int(len(res)),
        "reservoir_polygon_wgs84_bounds": _gdw_bounds(res),
    }


def _gdw_manual_exact_assign(pts_metric, sub_metric):
    rows = []
    reps = sub_metric.geometry.representative_point()
    try:
        sindex = sub_metric.sindex
    except Exception:
        sindex = None
    for _, prow in pts_metric.iterrows():
        geom = prow.geometry
        if geom is None or geom.is_empty:
            continue
        candidates = list(sindex.query(geom, predicate="intersects")) if sindex is not None else list(range(len(sub_metric)))
        hits = []
        for j in candidates:
            poly = sub_metric.iloc[int(j)].geometry
            if geom.intersects(poly):
                hits.append((float(geom.distance(reps.iloc[int(j)])), int(sub_metric.iloc[int(j)]["GRIDCODE"])))
        if hits:
            hits.sort()
            rows.append({"_bar_idx": int(prow["_bar_idx"]), "GRIDCODE": hits[0][1], "assignment_method": "point_intersects", "assignment_distance_m": 0.0})
    return pd.DataFrame(rows)


def _gdw_assign_barrier_points(gpd, barriers_wgs, sub_wgs, sub_metric):
    minx, miny, maxx, maxy = sub_wgs.total_bounds
    pad = float(GDW_BBOX_PAD_DEG)
    cand = barriers_wgs.cx[minx - pad:maxx + pad, miny - pad:maxy + pad].copy()
    if cand.empty:
        return cand, {
            "bbox_candidate_barrier_count": 0,
            "point_exact_assignment_count": 0,
            "point_nearest_assignment_count": 0,
            "point_unmatched_candidate_count": 0,
        }
    cand = cand.reset_index(drop=True)
    cand["_bar_idx"] = np.arange(len(cand), dtype=int)
    pts_metric = cand.to_crs(sub_metric.crs)
    sub_map = sub_metric[["GRIDCODE", "geometry"]].reset_index(drop=True)

    try:
        exact_g = gpd.sjoin(pts_metric, sub_map, how="left", predicate="intersects")
        exact_g = exact_g.dropna(subset=["GRIDCODE"]).copy()
        if not exact_g.empty:
            exact_g["GRIDCODE"] = pd.to_numeric(exact_g["GRIDCODE"], errors="coerce").astype(int)
            reps = sub_map.geometry.representative_point()
            exact_g["_tie"] = [
                float(row.geometry.distance(reps.iloc[int(row["index_right"])]))
                if pd.notna(row.get("index_right")) else float("inf")
                for _, row in exact_g.iterrows()
            ]
            exact = pd.DataFrame(
                exact_g.sort_values(["_bar_idx", "_tie", "GRIDCODE"])
                .drop_duplicates("_bar_idx")[["_bar_idx", "GRIDCODE"]]
            )
            exact["assignment_method"] = "point_intersects"
            exact["assignment_distance_m"] = 0.0
        else:
            exact = pd.DataFrame(columns=["_bar_idx", "GRIDCODE", "assignment_method", "assignment_distance_m"])
    except Exception as e:
        log(f"[GDW] spatial-index point join failed; using manual intersects: {e}")
        exact = _gdw_manual_exact_assign(pts_metric, sub_map)

    exact_ids = set(pd.to_numeric(exact.get("_bar_idx", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).tolist())
    unmatched = pts_metric[~pts_metric["_bar_idx"].isin(exact_ids)].copy()
    nearest = pd.DataFrame(columns=["_bar_idx", "GRIDCODE", "assignment_method", "assignment_distance_m"])
    if not unmatched.empty and float(GDW_POINT_TOLERANCE_M) > 0:
        try:
            near_g = gpd.sjoin_nearest(
                unmatched, sub_map, how="left",
                max_distance=float(GDW_POINT_TOLERANCE_M),
                distance_col="assignment_distance_m",
            )
            near_g = near_g.dropna(subset=["GRIDCODE", "assignment_distance_m"]).copy()
            if not near_g.empty:
                near_g["GRIDCODE"] = pd.to_numeric(near_g["GRIDCODE"], errors="coerce").astype(int)
                near_g["assignment_distance_m"] = pd.to_numeric(near_g["assignment_distance_m"], errors="coerce")
                nearest = pd.DataFrame(
                    near_g.sort_values(["_bar_idx", "assignment_distance_m", "GRIDCODE"])
                    .drop_duplicates("_bar_idx")[["_bar_idx", "GRIDCODE", "assignment_distance_m"]]
                )
                nearest["assignment_method"] = "point_nearest_within_tolerance"
        except Exception as e:
            log(f"[GDW] sjoin_nearest failed; using manual nearest search: {e}")
            rows = []
            for _, prow in unmatched.iterrows():
                dist = sub_map.geometry.distance(prow.geometry)
                if len(dist) == 0:
                    continue
                j = int(dist.idxmin())
                d = float(dist.loc[j])
                if d <= float(GDW_POINT_TOLERANCE_M):
                    rows.append({
                        "_bar_idx": int(prow["_bar_idx"]),
                        "GRIDCODE": int(sub_map.loc[j, "GRIDCODE"]),
                        "assignment_method": "point_nearest_manual",
                        "assignment_distance_m": d,
                    })
            nearest = pd.DataFrame(rows)

    assignments = pd.concat([exact, nearest], ignore_index=True)
    if assignments.empty:
        assigned = cand.iloc[0:0].copy()
        assigned["GRIDCODE"] = pd.Series(dtype=int)
        assigned["assignment_method"] = pd.Series(dtype=object)
        assigned["assignment_distance_m"] = pd.Series(dtype=float)
    else:
        assignments["_bar_idx"] = pd.to_numeric(assignments["_bar_idx"], errors="coerce").astype(int)
        assignments["GRIDCODE"] = pd.to_numeric(assignments["GRIDCODE"], errors="coerce").astype(int)
        assignments = assignments.sort_values(["_bar_idx", "assignment_distance_m", "GRIDCODE"]).drop_duplicates("_bar_idx")
        assigned = cand.merge(assignments, on="_bar_idx", how="inner")
        assigned = gpd.GeoDataFrame(assigned, geometry="geometry", crs=4326)
        assigned = assigned.sort_values(["GRIDCODE", "GDW_ID"]).drop_duplicates("GDW_ID").reset_index(drop=True)

    assigned_ids = set(assigned["_bar_idx"].astype(int).tolist()) if not assigned.empty else set()
    diag = {
        "bbox_candidate_barrier_count": int(len(cand)),
        "point_exact_assignment_count": int((assigned.get("assignment_method", pd.Series(dtype=str)) == "point_intersects").sum()) if not assigned.empty else 0,
        "point_nearest_assignment_count": int(assigned.get("assignment_method", pd.Series(dtype=str)).astype(str).str.startswith("point_nearest").sum()) if not assigned.empty else 0,
        "point_assigned_unique_barrier_count": int(assigned["GDW_ID"].nunique()) if not assigned.empty else 0,
        "point_unmatched_candidate_count": int(len(cand) - len(assigned_ids)),
        "point_nearest_distance_max_m": float(assigned.loc[assigned["assignment_distance_m"] > 0, "assignment_distance_m"].max()) if (not assigned.empty and bool((assigned["assignment_distance_m"] > 0).any())) else 0.0,
        "point_nearest_distance_mean_m": float(assigned.loc[assigned["assignment_distance_m"] > 0, "assignment_distance_m"].mean()) if (not assigned.empty and bool((assigned["assignment_distance_m"] > 0).any())) else 0.0,
    }
    return assigned, diag


def _gdw_reservoir_polygon_pairs(gpd, reservoirs_wgs, sub_wgs, sub_metric):
    if reservoirs_wgs.empty:
        return pd.DataFrame(), {"bbox_candidate_reservoir_count": 0, "reservoir_polygon_pair_count": 0}
    minx, miny, maxx, maxy = sub_wgs.total_bounds
    pad = float(GDW_BBOX_PAD_DEG)
    cand = reservoirs_wgs.cx[minx - pad:maxx + pad, miny - pad:maxy + pad].copy()
    if cand.empty:
        return pd.DataFrame(), {"bbox_candidate_reservoir_count": 0, "reservoir_polygon_pair_count": 0}
    cand = cand.reset_index(drop=True)
    cand["_res_idx"] = np.arange(len(cand), dtype=int)
    res_metric = _gdw_repair_polygon_geometries(cand.to_crs(sub_metric.crs))
    sub_map = sub_metric[["GRIDCODE", "geometry"]].reset_index(drop=True)
    try:
        pairs = gpd.sjoin(res_metric[["_res_idx", "GDW_ID", "geometry"]], sub_map, how="inner", predicate="intersects")
    except Exception as e:
        log(f"[GDW] reservoir polygon sjoin failed; no polygon fallback will be used: {e}")
        return pd.DataFrame(), {"bbox_candidate_reservoir_count": int(len(cand)), "reservoir_polygon_pair_count": 0, "reservoir_polygon_join_error": repr(e)}
    if pairs.empty:
        return pd.DataFrame(), {"bbox_candidate_reservoir_count": int(len(cand)), "reservoir_polygon_pair_count": 0}
    res_lookup = res_metric.set_index("_res_idx")
    rows = []
    for _, row in pairs.iterrows():
        ridx = int(row["_res_idx"])
        sidx = int(row["index_right"])
        rgeom = res_lookup.loc[ridx, "geometry"]
        sgeom = sub_map.iloc[sidx].geometry
        try:
            ia = float(rgeom.intersection(sgeom).area)
        except Exception:
            ia = 0.0
        if ia <= 0:
            continue
        ra = float(rgeom.area)
        rows.append({
            "GDW_ID": int(row["GDW_ID"]),
            "GRIDCODE": int(sub_map.iloc[sidx]["GRIDCODE"]),
            "reservoir_intersection_area_km2": ia / 1.0e6,
            "reservoir_polygon_area_km2_geom": ra / 1.0e6,
            "reservoir_intersection_fraction": ia / (ra + 1.0e-12),
        })
    pair_df = pd.DataFrame(rows)
    return pair_df, {
        "bbox_candidate_reservoir_count": int(len(cand)),
        "reservoir_polygon_pair_count": int(len(pair_df)),
        "reservoir_polygon_unique_gdw_count": int(pair_df["GDW_ID"].nunique()) if not pair_df.empty else 0,
    }


def _gdw_combine_assignments(gpd, barriers_wgs, point_assigned, polygon_pairs):
    point_ids = set(point_assigned["GDW_ID"].astype(int).tolist()) if not point_assigned.empty else set()
    fallback = pd.DataFrame()
    if not polygon_pairs.empty:
        best = polygon_pairs.sort_values(
            ["GDW_ID", "reservoir_intersection_area_km2", "GRIDCODE"],
            ascending=[True, False, True],
        ).drop_duplicates("GDW_ID")
        best = best[~best["GDW_ID"].isin(point_ids)].copy()
        if not best.empty:
            fallback = barriers_wgs.merge(best[["GDW_ID", "GRIDCODE"]], on="GDW_ID", how="inner")
            fallback["assignment_method"] = "reservoir_polygon_max_overlap"
            fallback["assignment_distance_m"] = 0.0
            fallback = gpd.GeoDataFrame(fallback, geometry="geometry", crs=4326)

    assigned = pd.concat([point_assigned, fallback], ignore_index=True)
    if assigned.empty:
        return gpd.GeoDataFrame(assigned, geometry="geometry", crs=4326), {
            "polygon_fallback_assignment_count": 0,
            "assigned_unique_barrier_count": 0,
        }
    assigned = gpd.GeoDataFrame(assigned, geometry="geometry", crs=4326)
    assigned = assigned.sort_values(["GDW_ID", "assignment_method"]).drop_duplicates("GDW_ID", keep="first")
    if not polygon_pairs.empty:
        same = polygon_pairs.copy()
        assigned = assigned.merge(same, on=["GDW_ID", "GRIDCODE"], how="left")
        assigned = gpd.GeoDataFrame(assigned, geometry="geometry", crs=4326)
    for c in ["reservoir_intersection_area_km2", "reservoir_polygon_area_km2_geom", "reservoir_intersection_fraction"]:
        if c not in assigned.columns:
            assigned[c] = 0.0
        assigned[c] = pd.to_numeric(assigned[c], errors="coerce").fillna(0.0)
    assigned = assigned.sort_values(["GRIDCODE", "GDW_ID"]).reset_index(drop=True)
    return assigned, {
        "polygon_fallback_assignment_count": int((assigned["assignment_method"] == "reservoir_polygon_max_overlap").sum()),
        "assigned_unique_barrier_count": int(assigned["GDW_ID"].nunique()),
    }


def _gdw_scale01(values: pd.Series) -> np.ndarray:
    x = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if not np.isfinite(x).any() or float(np.nanmax(x)) <= 0:
        return np.zeros_like(x, dtype=float)
    return np.log1p(x) / (math.log1p(float(np.nanmax(x))) + 1.0e-12)


def _gdw_summary_from_assignments(sub_metric, assigned: pd.DataFrame) -> pd.DataFrame:
    area_lookup = sub_metric.set_index("GRIDCODE")["subbasin_area_km2_geom"].to_dict()
    rows = []
    for gid in sub_metric["GRIDCODE"].astype(int).tolist():
        gg = assigned[assigned["GRIDCODE"] == gid].copy() if not assigned.empty else assigned.copy()
        sub_area = max(float(area_lookup.get(gid, 1.0)), 1.0e-12)
        if gg.empty:
            rows.append({"GRIDCODE": gid, **{c: 0.0 for c in GDW_STATIC_FEATURES if c not in {"gdw_res_storage_proxy", "gdw_dor_proxy"}}})
            continue
        gg = gg.drop_duplicates("GDW_ID")
        res = gg[gg["has_reservoir"] > 0].copy()
        if not res.empty:
            intersect_sum = float(res.get("reservoir_intersection_area_km2", pd.Series(np.zeros(len(res)), index=res.index)).clip(lower=0.0).sum())
            reported_sum = float(res["Area_skm_num"].clip(lower=0.0).sum())
            res_area = intersect_sum if intersect_sum > 0 else reported_sum
            max_intersection = float(res.get("reservoir_intersection_area_km2", pd.Series(np.zeros(len(res)), index=res.index)).max())
            if max_intersection <= 0:
                max_intersection = float(res["Area_skm_num"].clip(lower=0.0).max())
        else:
            res_area = 0.0
            max_intersection = 0.0
        dor = gg["Dor_pc_num"].replace([np.inf, -np.inf], np.nan).dropna().clip(lower=0.0, upper=10000.0)
        rows.append({
            "GRIDCODE": gid,
            "gdw_barrier_count": float(gg["GDW_ID"].nunique()),
            "gdw_res_count": float(res["GDW_ID"].nunique()) if not res.empty else 0.0,
            "gdw_res_area_km2": res_area,
            "gdw_res_area_frac": float(np.clip(res_area / sub_area, 0.0, 1.0)),
            "gdw_max_intersection_frac": float(np.clip(max_intersection / sub_area, 0.0, 1.0)),
            "gdw_cap_mcm_sum": float(gg["Cap_mcm_num"].clip(lower=0.0).sum()),
            "gdw_dor_pc_max": float(dor.max()) if len(dor) else 0.0,
            "gdw_dor_pc_mean": float(dor.mean()) if len(dor) else 0.0,
            "gdw_use_irri_count": float(gg.loc[gg["gdw_use_irri"] > 0, "GDW_ID"].nunique()),
            "gdw_use_elec_count": float(gg.loc[gg["gdw_use_elec"] > 0, "GDW_ID"].nunique()),
            "gdw_use_supp_count": float(gg.loc[gg["gdw_use_supp"] > 0, "GDW_ID"].nunique()),
            "gdw_use_fcon_count": float(gg.loc[gg["gdw_use_fcon"] > 0, "GDW_ID"].nunique()),
        })
    summary = pd.DataFrame(rows)
    summary["gdw_res_storage_proxy"] = np.log1p(summary["gdw_cap_mcm_sum"] + 12.0 * summary["gdw_res_area_km2"])
    summary["gdw_dor_proxy"] = (
        0.50 * np.log1p(summary["gdw_barrier_count"])
        + 0.35 * np.log1p(summary["gdw_cap_mcm_sum"])
        + 0.015 * summary["gdw_dor_pc_max"].clip(0.0, 100.0)
        + 12.0 * summary["gdw_res_area_frac"]
    ).clip(0.0, 15.0)
    return summary[["GRIDCODE"] + GDW_STATIC_FEATURES].sort_values("GRIDCODE").reset_index(drop=True)


def _gdw_enrich_static(static_df: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    base = static_df.drop(columns=GDW_STATIC_FEATURES + GDW_STATIC_FEATURE_NORM_COLS, errors="ignore").copy()
    enriched = base.merge(summary[["GRIDCODE"] + GDW_STATIC_FEATURES], on="GRIDCODE", how="left", validate="one_to_one")
    raw = pd.DataFrame(index=enriched.index)
    norm = pd.DataFrame(index=enriched.index)
    for c in GDW_STATIC_FEATURES:
        vals = pd.to_numeric(enriched[c], errors="coerce").fillna(0.0)
        raw[c] = vals.to_numpy(dtype=float)
        norm[c + "_n"] = _gdw_scale01(vals)
    enriched = enriched.drop(columns=GDW_STATIC_FEATURES + GDW_STATIC_FEATURE_NORM_COLS, errors="ignore")
    return pd.concat([enriched, raw, norm], axis=1).copy().sort_values("GRIDCODE").reset_index(drop=True)


def _gdw_daily_signal_from_assignments(assigned: pd.DataFrame, basin_ids: Sequence[int], dates: pd.DatetimeIndex) -> np.ndarray:
    signal = np.zeros((len(dates), len(basin_ids)), dtype=np.float32)
    if assigned.empty:
        return signal
    id_to_pos = {int(g): j for j, g in enumerate(basin_ids)}
    years = np.asarray(pd.DatetimeIndex(dates).year, dtype=float)
    aa = assigned.copy()
    aa["strength"] = (
        0.10
        + np.log1p(aa["Cap_mcm_num"].clip(0.0, 1.0e6))
        + 0.25 * np.log1p(aa["Area_skm_num"].clip(0.0, 1.0e5))
        + 0.01 * aa["Dor_pc_num"].clip(0.0, 100.0)
    )
    for gid, gg in aa.groupby("GRIDCODE"):
        pos = id_to_pos.get(int(gid))
        if pos is None:
            continue
        if not GDW_USE_YEAR_DYNAMIC_SIGNAL:
            signal[:, pos] = 1.0
            continue
        total = float(gg["strength"].sum()) + 1.0e-12
        s = np.zeros(len(dates), dtype=np.float32)
        for _, row in gg.iterrows():
            ay = float(row.get("active_year", pd.Timestamp(START_DATE).year))
            iy = float(row.get("inactive_year", np.inf))
            if not np.isfinite(ay):
                continue
            active = (years >= ay) & (years < iy)
            s += float(row["strength"]) * active.astype(np.float32)
        signal[:, pos] = np.clip(s / total, 0.0, 1.0)
    return signal


def _gdw_mapping_cache_paths(cfg: BasinConfig):
    cache_dir = Path(GDW_CACHE_DIR) / cfg.key
    cache_dir.mkdir(parents=True, exist_ok=True)
    return {
        "dir": cache_dir,
        "summary": cache_dir / f"{cfg.key}_gdw_subbasin_summary_all.csv",
        "catalog": cache_dir / f"{cfg.key}_gdw_assignment_catalog_all.csv",
        "meta": cache_dir / f"{cfg.key}_gdw_cache_meta.json",
        "diagnostics": cache_dir / f"{cfg.key}_gdw_spatial_diagnostics.json",
        "error": cache_dir / f"{cfg.key}_gdw_overlay_error.txt",
        "geojson": cache_dir / f"{cfg.key}_gdw_assigned_points.geojson",
    }


def _gdw_load_or_build_mapping(cfg: BasinConfig):
    """Build a reusable GIS-only mapping cache for all polygons in one basin shapefile."""
    if not USE_GDW_RESERVOIR:
        return pd.DataFrame(), pd.DataFrame(), {"gdw_disabled": True}
    shp = str(cfg.subbasin_shp_path or "").replace("\\", "/")
    if not shp or not Path(shp).exists():
        raise FileNotFoundError(f"[{cfg.key}] subbasin shapefile not found: {shp}")
    if not Path(GDW_BARRIERS_SHP_PATH).exists() and not Path(GDW_BARRIERS_TXT_PATH).exists():
        raise FileNotFoundError(f"GDW barrier source not found: {GDW_BARRIERS_SHP_PATH}; {GDW_BARRIERS_TXT_PATH}")
    try:
        import geopandas as gpd  # type: ignore
        import shapely  # noqa: F401
        import pyproj  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "GDW coupling requires geopandas, shapely and pyproj in the same Python environment used for training. "
            f"Import error: {e}"
        ) from e

    paths = _gdw_mapping_cache_paths(cfg)
    signature = _gdw_cache_signature(cfg, shp)
    if not GDW_REFRESH_CACHE and all(paths[k].exists() for k in ["summary", "catalog", "meta", "diagnostics"]):
        try:
            old_sig = json.loads(paths["meta"].read_text(encoding="utf-8"))
            summary = pd.read_csv(paths["summary"])
            catalog = pd.read_csv(paths["catalog"])
            diagnostics = json.loads(paths["diagnostics"].read_text(encoding="utf-8"))
            assigned_count = int(pd.to_numeric(summary.get("gdw_barrier_count", 0), errors="coerce").fillna(0).sum())
            if old_sig == signature and (assigned_count > 0 or GDW_ALLOW_ZERO_CACHE):
                log(f"[GDW] [{cfg.key}] loaded GIS mapping cache: barriers={assigned_count}, {paths['dir']}")
                return catalog, summary, diagnostics
        except Exception as e:
            log(f"[GDW] [{cfg.key}] mapping cache rejected; rebuilding: {e}")

    try:
        sub_wgs, sub_metric, sub_diag = _gdw_prepare_subbasins(gpd, cfg, basin_ids=None)
        barriers_wgs, bar_diag = _gdw_standardize_barriers(gpd)
        reservoirs_wgs, res_diag = _gdw_standardize_reservoirs(gpd)
        point_assigned, point_diag = _gdw_assign_barrier_points(gpd, barriers_wgs, sub_wgs, sub_metric)
        polygon_pairs, poly_diag = _gdw_reservoir_polygon_pairs(gpd, reservoirs_wgs, sub_wgs, sub_metric)
        assigned, combine_diag = _gdw_combine_assignments(gpd, barriers_wgs, point_assigned, polygon_pairs)
        diagnostics = {
            "cache_schema": GDW_CACHE_SCHEMA,
            "basin_key": cfg.key,
            **sub_diag,
            **bar_diag,
            **res_diag,
            **point_diag,
            **poly_diag,
            **combine_diag,
            "point_tolerance_m": float(GDW_POINT_TOLERANCE_M),
            "bbox_pad_deg": float(GDW_BBOX_PAD_DEG),
        }
        _gdw_json_dump(diagnostics, paths["diagnostics"])
        assigned_count = int(assigned["GDW_ID"].nunique()) if not assigned.empty else 0
        if assigned_count == 0:
            raise RuntimeError(
                f"[{cfg.key}] GDW mapping produced zero barriers. Inspect {paths['diagnostics']}. "
                f"Because local subbasins are Albers and GDW is WGS84, the critical check is whether the .prj is correct and "
                f"the transformed WGS84 bounds overlap China; coordinate decimal precision is not the cause."
            )

        summary = _gdw_summary_from_assignments(sub_metric, assigned)
        catalog_cols = [
            "GRIDCODE", "GDW_ID", "assignment_method", "assignment_distance_m", "geometry_source",
            "reservoir_intersection_area_km2", "reservoir_polygon_area_km2_geom", "reservoir_intersection_fraction",
            "Res_name", "Dam_name", "River", "Main_basin", "Sub_basin", "Country", "Admin_unit",
            "Year_dam", "Pre_year", "active_year", "inactive_year", "Cap_mcm", "Cap_mcm_num",
            "Dor_pc", "Dor_pc_num", "Area_skm", "Area_skm_num", "Main_use", "Use_irri",
            "Use_elec", "Use_supp", "Use_fcon", "Quality", "Orig_src", "Poly_src", "Instream",
            "Long_riv", "Lat_riv", "Long_dam", "Lat_dam", "has_reservoir",
        ]
        keep = [c for c in catalog_cols if c in assigned.columns]
        catalog = pd.DataFrame(assigned.drop(columns="geometry", errors="ignore"))[keep].copy()
        catalog["GRIDCODE"] = pd.to_numeric(catalog["GRIDCODE"], errors="coerce").astype("Int64")
        catalog["GDW_ID"] = pd.to_numeric(catalog["GDW_ID"], errors="coerce").astype("Int64")
        catalog = catalog.dropna(subset=["GRIDCODE", "GDW_ID"]).copy()
        catalog["GRIDCODE"] = catalog["GRIDCODE"].astype(int)
        catalog["GDW_ID"] = catalog["GDW_ID"].astype(int)
        catalog = catalog.sort_values(["GRIDCODE", "GDW_ID"]).reset_index(drop=True)
        summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
        catalog.to_csv(paths["catalog"], index=False, encoding="utf-8-sig")
        _gdw_json_dump(signature, paths["meta"])
        try:
            assigned[["GRIDCODE", "GDW_ID", "assignment_method", "assignment_distance_m", "geometry"]].to_file(paths["geojson"], driver="GeoJSON")
        except Exception as e:
            diagnostics["assigned_geojson_write_warning"] = repr(e)
            _gdw_json_dump(diagnostics, paths["diagnostics"])
        if paths["error"].exists():
            paths["error"].unlink()
        regulated = int((summary["gdw_barrier_count"] > 0).sum())
        log(
            f"[GDW] [{cfg.key}] GIS mapping succeeded: barriers={assigned_count}, "
            f"reservoirs={int(summary['gdw_res_count'].sum())}, regulated_subbasins={regulated}, "
            f"point_exact={point_diag['point_exact_assignment_count']}, point_nearest={point_diag['point_nearest_assignment_count']}, "
            f"polygon_fallback={combine_diag['polygon_fallback_assignment_count']}"
        )
        return catalog, summary, diagnostics
    except Exception:
        paths["error"].write_text(traceback.format_exc(), encoding="utf-8")
        raise


def build_gdw_reservoir_pack(cfg: BasinConfig, static_df: pd.DataFrame, basin_ids: Sequence[int], dates: pd.DatetimeIndex):
    if not USE_GDW_RESERVOIR:
        return _gdw_zero_pack(static_df, basin_ids, dates)
    try:
        catalog_all, summary_all, _ = _gdw_load_or_build_mapping(cfg)
        selected_ids = [int(x) for x in basin_ids]
        summary_base = pd.DataFrame({"GRIDCODE": selected_ids})
        summary = summary_base.merge(summary_all, on="GRIDCODE", how="left", validate="one_to_one")
        for c in GDW_STATIC_FEATURES:
            summary[c] = pd.to_numeric(summary[c], errors="coerce").fillna(0.0)
        catalog = catalog_all[catalog_all["GRIDCODE"].isin(selected_ids)].copy() if not catalog_all.empty else catalog_all.copy()
        enriched = _gdw_enrich_static(static_df, summary)
        daily_signal = _gdw_daily_signal_from_assignments(catalog, selected_ids, dates)
        assigned_count = int(summary["gdw_barrier_count"].sum())
        available = assigned_count > 0
        if not available and (GDW_FAIL_IF_ZERO or GDW_RESERVOIR_REQUIRED):
            raise RuntimeError(f"[{cfg.key}] GDW cache contains barriers, but none intersect the model-selected GRIDCODE set.")
        return enriched, catalog, summary, daily_signal, available
    except Exception:
        cache_paths = _gdw_mapping_cache_paths(cfg)
        cache_paths["error"].write_text(traceback.format_exc(), encoding="utf-8")
        if GDW_RESERVOIR_REQUIRED or GDW_FAIL_IF_ZERO:
            raise
        log(f"[GDW] [WARN] coupling failed for {cfg.key}; controls disabled. See {cache_paths['error']}")
        return _gdw_zero_pack(static_df, basin_ids, dates)


def run_gdw_preflight_only() -> None:
    """Validate only GDW-to-Albers spatial coupling; do not read forcings or start training."""
    ensure_dir(OUT_DIR)
    rows = []
    for cfg in BASIN_CONFIGS:
        catalog, summary, diagnostics = _gdw_load_or_build_mapping(cfg)
        bdir = Path(OUT_DIR) / cfg.key
        bdir.mkdir(parents=True, exist_ok=True)
        catalog.to_csv(bdir / f"gdw_barrier_assignment_catalog_{cfg.key}.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(bdir / f"gdw_subbasin_reservoir_summary_{cfg.key}.csv", index=False, encoding="utf-8-sig")
        assigned = int(pd.to_numeric(summary.get("gdw_barrier_count", 0), errors="coerce").fillna(0).sum())
        reservoirs = int(pd.to_numeric(summary.get("gdw_res_count", 0), errors="coerce").fillna(0).sum())
        regulated = int((pd.to_numeric(summary.get("gdw_barrier_count", 0), errors="coerce").fillna(0) > 0).sum())
        row = {
            "basin_key": cfg.key,
            "gdw_available": assigned > 0,
            "assigned_barriers": assigned,
            "assigned_reservoirs": reservoirs,
            "regulated_subbasins": regulated,
            "catalog_rows": int(len(catalog)),
            "point_exact": int(diagnostics.get("point_exact_assignment_count", 0)),
            "point_nearest": int(diagnostics.get("point_nearest_assignment_count", 0)),
            "polygon_fallback": int(diagnostics.get("polygon_fallback_assignment_count", 0)),
            "subbasin_crs_name": diagnostics.get("subbasin_crs_name"),
            "subbasin_crs_method": diagnostics.get("subbasin_crs_method"),
            "metric_crs_used": diagnostics.get("metric_crs_used"),
            "subbasin_wgs84_bounds": json.dumps(diagnostics.get("subbasin_wgs84_bounds")),
        }
        rows.append(row)
        if assigned == 0 and (GDW_FAIL_IF_ZERO or GDW_RESERVOIR_REQUIRED):
            raise RuntimeError(f"GDW preflight returned zero barriers for {cfg.key}")
    report = {"model_version": MODEL_VERSION, "cache_schema": GDW_CACHE_SCHEMA, "basins": rows}
    (Path(OUT_DIR) / "gdw_preflight_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(Path(OUT_DIR) / "gdw_preflight_summary.csv", index=False, encoding="utf-8-sig")
    log(f"GDW Albers preflight outputs written to {OUT_DIR}: {rows}")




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
    lucc_years, lucc_frac_yearly, dynamic_lucc_available = _read_dynamic_lucc_yearly(cfg, static_df, basin_ids)
    static_df = _enrich_static_with_dynamic_lucc(static_df, lucc_years, lucc_frac_yearly)
    static_df, gdw_catalog, gdw_subbasin_table, gdw_daily_signal, gdw_available = build_gdw_reservoir_pack(cfg, static_df, basin_ids, dates)
    lucc_i0, lucc_i1, lucc_alpha = _make_lucc_time_weights(dates, lucc_years, DYNAMIC_LUCC_MODE)
    monthly = build_monthly_climate(dates, pre, temp, pet)

    log(f"[{cfg.key}] selected subbasins={len(basin_ids)}, outlet={outlet_gridcode}, area={area_km2.sum():.2f} km2")
    log(f"[{cfg.key}] mean P={np.nanmean(pre):.3f} mm/d, PET={np.nanmean(pet):.3f} mm/d, T={np.nanmean(temp):.3f} C")
    log(f"[{cfg.key}] dynamic_lucc={dynamic_lucc_available}, mode={DYNAMIC_LUCC_MODE}, years={int(lucc_years[0])}->{int(lucc_years[-1])}")
    log(f"[{cfg.key}] gdw_reservoir_available={gdw_available}, gdw_barriers={GDW_BARRIERS_SHP_PATH}, gdw_reservoirs={GDW_RESERVOIRS_SHP_PATH}, cache={GDW_CACHE_DIR}")

    return ForcingPack(
        cfg, basin_index, dates, basin_ids, static_df, qobs, area_km2, pre, temp, pet, monthly,
        lucc_years, lucc_frac_yearly, lucc_i0, lucc_i1, lucc_alpha, dynamic_lucc_available,
        gdw_catalog, gdw_subbasin_table, gdw_daily_signal, gdw_available,
        routing_edges, outlet_gridcode, cfg.outlet_name,
    )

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
    "cropland_dyn_mean_n", "forest_dyn_mean_n", "water_dyn_mean_n", "impervious_dyn_mean_n", "wetland_dyn_mean_n", "veg_dyn_mean_n",
    "cropland_dyn_trend_n", "forest_dyn_trend_n", "water_dyn_trend_n", "impervious_dyn_trend_n", "wetland_dyn_trend_n", "lucc_change_intensity_n",
    "gdw_barrier_count_n", "gdw_res_count_n", "gdw_res_area_km2_n", "gdw_res_area_frac_n",
    "gdw_max_intersection_frac_n", "gdw_cap_mcm_sum_n", "gdw_dor_pc_max_n", "gdw_dor_pc_mean_n",
    "gdw_use_irri_count_n", "gdw_use_elec_count_n", "gdw_use_supp_count_n", "gdw_use_fcon_count_n",
    "gdw_res_storage_proxy_n", "gdw_dor_proxy_n",
]

PARAM_BOUNDS = {
    "cmax": (0.0, 7.0),
    "tt": (-3.5, 3.5),
    "tr": (0.35, 5.0),
    "scf": (0.65, 1.45),
    "ddf": (0.25, 8.5),
    "ddf_ice": (0.10, 10.0),
    "ice_depth": (50.0, 12000.0),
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
    "k_mid": (0.003, 0.30),
    "kperc": (0.001, 0.25),
    "perc_deep": (0.15, 0.85),
    "k2": (0.0003, 0.12),
    "base_exp": (0.75, 2.50),
    "route_tau": (0.50, 6.0),
    "route_x": (0.0, 0.46),
}

PARAM_DEFAULTS = {
    "cmax": 1.5,
    "tt": 0.0,
    "tr": 1.6,
    "scf": 1.0,
    "ddf": 3.2,
    "ddf_ice": 4.5,
    "ice_depth": 2500.0,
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
    "k_mid": 0.055,
    "kperc": 0.035,
    "perc_deep": 0.45,
    "k2": 0.012,
    "base_exp": 1.25,
    "route_tau": 1.35,
    "route_x": 0.08,
}


class StaticAttributeEncoder(nn.Module):
    """Transferable physiographic encoder.

    It replaces the former basin-ID lookup embedding. The same encoder can be used for
    unseen basins because it depends only on portable static attributes.
    """

    def __init__(self, static_dim: int, hidden_dim: int, token_dim: int, n_proto: int):
        super().__init__()
        self.n_proto = int(n_proto)
        self.token_dim = int(token_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(static_dim),
            nn.Linear(static_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.token_head = nn.Linear(hidden_dim, token_dim)
        self.proto_head = nn.Linear(hidden_dim, n_proto)

    def forward(self, static_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(static_x)
        token = torch.tanh(self.token_head(h))
        proto = torch.softmax(self.proto_head(h), dim=-1)
        return token, proto


class SharedLSTMParameterLearner(nn.Module):
    """Static attributes + monthly hydroclimate signatures -> bounded HBV parameters.

    Unlike the older three-basin implementation, this class has no nn.Embedding for basin IDs.
    Transferability comes from the attribute-conditioned token and hydroclimatic prototypes.
    """

    def __init__(self, static_dim: int, monthly_dim: int, hidden_size: int, token_dim: int, n_proto: int):
        super().__init__()
        self.names = list(PARAM_BOUNDS.keys())
        self.static_encoder = StaticAttributeEncoder(static_dim, STATIC_ENCODER_HIDDEN, token_dim, n_proto)
        self.token_dim = int(token_dim)
        self.n_proto = int(n_proto)
        seq_input_dim = static_dim + monthly_dim + token_dim + n_proto
        head_static_dim = static_dim + token_dim + n_proto
        self.lstm = nn.LSTM(
            input_size=seq_input_dim,
            hidden_size=hidden_size,
            num_layers=LSTM_NUM_LAYERS,
            dropout=LSTM_DROPOUT if LSTM_NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size + head_static_dim),
            nn.Linear(hidden_size + head_static_dim, max(64, hidden_size)),
            nn.SiLU(),
            nn.Linear(max(64, hidden_size), len(self.names)),
        )
        self._init_prior()

    def _init_prior(self) -> None:
        with torch.no_grad():
            last = self.head[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            for i, name in enumerate(self.names):
                lo, hi = PARAM_BOUNDS[name]
                last.bias[i] = inv_bound(PARAM_DEFAULTS[name], lo, hi)

    def forward(self, static_x: torch.Tensor, monthly_x: torch.Tensor) -> Dict[str, torch.Tensor]:
        token, proto = self.static_encoder(static_x)
        s_aug = torch.cat([static_x, token, proto], dim=-1)
        s_rep = s_aug.unsqueeze(1).expand(-1, monthly_x.shape[1], -1)
        seq = torch.cat([monthly_x, s_rep], dim=-1)
        out, _ = self.lstm(seq)
        z = self.head(torch.cat([out[:, -1, :], s_aug], dim=-1))
        params: Dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.names):
            lo, hi = PARAM_BOUNDS[name]
            params[name] = bound(z[:, i], lo, hi)
        for i in range(self.n_proto):
            params[f"proto_{i}"] = proto[:, i]
        for i in range(self.token_dim):
            params[f"token_{i}"] = token[:, i]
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
        # Static LUCC columns are retained as fallbacks/reference conditions.
        self.cropland = torch.tensor(forc.static_df["cropland"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.forest = torch.tensor(forc.static_df["forest"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.shrub = torch.tensor(forc.static_df["shrub"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.grassland = torch.tensor(forc.static_df["grassland"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.water_lu = torch.tensor(forc.static_df["water_lu"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.snowice_lu = torch.tensor(forc.static_df["snowice_lu"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.barren_lu = torch.tensor(forc.static_df["barren_lu"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.impervious = torch.tensor(forc.static_df["impervious_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.wetland_lu = torch.tensor(forc.static_df["wetland_lu"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.veg_frac = torch.tensor(forc.static_df["veg_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.snowice = torch.tensor(forc.static_df["snowice_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.glacier_frac = torch.tensor(forc.static_df["glacier_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.rock_frac = torch.tensor(forc.static_df["rock_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.thin_frac = torch.tensor(forc.static_df["thin_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.slope_n = torch.tensor(forc.static_df["slope_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.twi_n = torch.tensor(forc.static_df["twi_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.elev_n = torch.tensor(forc.static_df["elev_mean_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.wet_frac_static = torch.tensor(forc.static_df["wet_frac"].values.astype(np.float32), dtype=DTYPE, device=device)

        self.dynamic_lucc_available = bool(forc.dynamic_lucc_available)
        self.lucc_years = np.asarray(forc.lucc_years, dtype=np.int32)
        self.lucc_frac_yearly = torch.tensor(forc.lucc_frac_yearly.astype(np.float32), dtype=DTYPE, device=device)
        self.lucc_time_i0 = torch.tensor(forc.lucc_time_i0.astype(np.int64), dtype=torch.long, device=device)
        self.lucc_time_i1 = torch.tensor(forc.lucc_time_i1.astype(np.int64), dtype=torch.long, device=device)
        self.lucc_time_alpha = torch.tensor(forc.lucc_time_alpha.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_reservoir_available = bool(forc.gdw_reservoir_available)
        self.gdw_daily_reservoir_signal = torch.tensor(forc.gdw_daily_reservoir_signal.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_res_count = torch.tensor(forc.static_df["gdw_res_count"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_res_area_km2 = torch.tensor(forc.static_df["gdw_res_area_km2"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_res_area_frac = torch.tensor(forc.static_df["gdw_res_area_frac"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_res_area_frac_n = torch.tensor(forc.static_df["gdw_res_area_frac_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_dor_proxy_n = torch.tensor(forc.static_df["gdw_dor_proxy_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        self.gdw_res_gate = (0.65 * self.gdw_dor_proxy_n + 0.35 * self.gdw_res_area_frac_n).clamp(0.0, 1.0)

        self.lucc_ref = torch.mean(self.lucc_frac_yearly, dim=0)
        self.cropland_ref = self.lucc_ref[:, 0]
        self.forest_ref = self.lucc_ref[:, 1]
        self.water_ref = self.lucc_ref[:, 4]
        self.snowice_ref = self.lucc_ref[:, 5]
        self.barren_ref = self.lucc_ref[:, 6]
        self.impervious_ref = self.lucc_ref[:, 7]
        self.wetland_ref = self.lucc_ref[:, 8]
        self.veg_ref = (self.lucc_ref[:, 0] + self.lucc_ref[:, 1] + self.lucc_ref[:, 2] + self.lucc_ref[:, 3] + self.lucc_ref[:, 8]).clamp(0.0, 1.0)

        # Regime gates: hydrologically interpretable, bounded controls. Reference gates use
        # multi-year CLCD means so process-consistency priors reflect the dynamic land-surface regime.
        cryo_evidence = (self.snowice_ref + 1.60 * self.glacier_frac).clamp(0.0, 1.0)
        self.cryo_gate = (cryo_evidence * (0.55 + 0.45 * self.elev_n)).clamp(0.0, 1.0)
        self.snow_gate = self.cryo_gate  # legacy alias used by prior output code.
        self.glacier_gate = (self.glacier_frac * (0.60 + 0.40 * self.elev_n)).clamp(0.0, 1.0)
        self.fast_gate = (0.15 + 0.55 * self.slope_n + 0.30 * self.rock_frac + 0.20 * self.thin_frac + 0.15 * self.impervious_ref).clamp(0.0, 1.0)
        self.deep_gate = (0.15 + 0.55 * self.twi_n + 0.25 * self.veg_ref + 0.20 * torch.maximum(self.wet_frac_static, self.wetland_ref)).clamp(0.0, 1.0)
        topo_np = np.asarray(self.routing.topo_level_of_node, dtype=np.float32)
        topo_den = float(np.nanmax(topo_np)) if np.isfinite(topo_np).any() and float(np.nanmax(topo_np)) > 0 else 1.0
        self.topo_level_n = torch.tensor(topo_np / topo_den, dtype=DTYPE, device=device).clamp(0.0, 1.0)
        self.log_area_n = torch.tensor(forc.static_df["log_area_n"].values.astype(np.float32), dtype=DTYPE, device=device)
        # Topology-aware routing priors. Large upstream depth/area lengthens travel time;
        # steep fast headwaters shorten it. Wet/low-slope reaches allow greater diffusion.
        self.route_tau_factor = (0.55 + 1.25 * self.topo_level_n + 0.45 * self.log_area_n + 0.25 * (1.0 - self.slope_n)).clamp(0.50, 2.80)
        self.route_x_factor = (0.65 + 0.65 * self.deep_gate + 0.25 * (1.0 - self.slope_n)).clamp(0.45, 1.50)
        log(f"[{self.key}] topology nodes={self.nbas}, reaches={self.routing.n_reaches}, levels={self.routing.n_levels}, outlet={self.outlet_gridcode}")

    def dynamic_landcover_at(self, t: int) -> Dict[str, torch.Tensor]:
        """Return dynamic CLCD fractions and derived gates for day index t."""
        if self.lucc_frac_yearly.ndim == 3:
            i0 = self.lucc_time_i0[int(t)]
            i1 = self.lucc_time_i1[int(t)]
            a = self.lucc_time_alpha[int(t)]
            lc0 = self.lucc_frac_yearly.index_select(0, i0.reshape(1))[0]
            lc1 = self.lucc_frac_yearly.index_select(0, i1.reshape(1))[0]
            lc = lc0 * (1.0 - a) + lc1 * a
        else:
            lc = torch.stack([self.cropland, self.forest, self.shrub, self.grassland, self.water_lu, self.snowice_lu, self.barren_lu, self.impervious, self.wetland_lu], dim=1)
        cropland = lc[:, 0].clamp(0.0, 1.0)
        forest = lc[:, 1].clamp(0.0, 1.0)
        shrub = lc[:, 2].clamp(0.0, 1.0)
        grassland = lc[:, 3].clamp(0.0, 1.0)
        water_lu = lc[:, 4].clamp(0.0, 1.0)
        snowice_lu = lc[:, 5].clamp(0.0, 1.0)
        barren_lu = lc[:, 6].clamp(0.0, 1.0)
        impervious_lu = lc[:, 7].clamp(0.0, 1.0)
        wetland_lu = lc[:, 8].clamp(0.0, 1.0)
        veg_frac = (cropland + forest + shrub + grassland + wetland_lu).clamp(0.0, 1.0)
        wet_proxy = torch.maximum(self.wet_frac_static, wetland_lu)
        cryo_evidence = (snowice_lu + 1.60 * self.glacier_frac).clamp(0.0, 1.0)
        cryo_gate = (cryo_evidence * (0.55 + 0.45 * self.elev_n)).clamp(0.0, 1.0)
        glacier_gate = (self.glacier_frac * (0.60 + 0.40 * self.elev_n)).clamp(0.0, 1.0)
        fast_gate = (0.15 + 0.55 * self.slope_n + 0.30 * self.rock_frac + 0.20 * self.thin_frac + 0.15 * impervious_lu).clamp(0.0, 1.0)
        deep_gate = (0.15 + 0.55 * self.twi_n + 0.25 * veg_frac + 0.20 * wet_proxy).clamp(0.0, 1.0)
        return {
            "cropland": cropland, "forest": forest, "shrub": shrub, "grassland": grassland,
            "water_lu": water_lu, "snowice_lu": snowice_lu, "barren_lu": barren_lu,
            "impervious_lu": impervious_lu, "wetland_lu": wetland_lu, "veg_frac": veg_frac,
            "water_frac": water_lu, "snowice_frac": torch.maximum(snowice_lu, self.glacier_frac),
            "cryo_gate": cryo_gate, "glacier_gate": glacier_gate, "fast_gate": fast_gate, "deep_gate": deep_gate,
        }

    def dynamic_lucc_yearly_dataframe(self) -> pd.DataFrame:
        arr = self.lucc_frac_yearly.detach().cpu().numpy()
        rows = []
        for yi, y in enumerate(self.lucc_years.tolist()):
            tmp = pd.DataFrame(arr[yi], columns=LUCC_CLASS_COLS)
            tmp.insert(0, "GRIDCODE", self.basin_ids)
            tmp.insert(0, "year", int(y))
            tmp.insert(0, "basin_key", self.key)
            tmp["veg_frac"] = tmp[["cropland", "forest", "shrub", "grassland", "wetland_lu"]].sum(axis=1).clip(0.0, 1.0)
            tmp["natural_veg_frac"] = tmp[["forest", "shrub", "grassland", "wetland_lu"]].sum(axis=1).clip(0.0, 1.0)
            rows.append(tmp)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def routing_topology_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "GRIDCODE": self.basin_ids,
            "downstream_GRIDCODE": self.routing.downstream_gridcode,
            "topo_level": self.routing.topo_level_of_node,
            "topo_level_n": self.topo_level_n.detach().cpu().numpy(),
            "route_tau_factor": self.route_tau_factor.detach().cpu().numpy(),
            "route_x_factor": self.route_x_factor.detach().cpu().numpy(),
            "cryo_gate": self.cryo_gate.detach().cpu().numpy(),
            "glacier_gate": self.glacier_gate.detach().cpu().numpy(),
            "snow_gate": self.snow_gate.detach().cpu().numpy(),
            "fast_gate": self.fast_gate.detach().cpu().numpy(),
            "deep_gate": self.deep_gate.detach().cpu().numpy(),
            "gdw_reservoir_gate": self.gdw_res_gate.detach().cpu().numpy(),
            "gdw_res_area_frac": self.gdw_res_area_frac.detach().cpu().numpy(),
            "gdw_dor_proxy_n": self.gdw_dor_proxy_n.detach().cpu().numpy(),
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
        self.param_learner = SharedLSTMParameterLearner(static_dim, monthly_dim, LSTM_HIDDEN_SIZE, TOKEN_DIM, PROTOTYPE_COUNT).to(device)

    def _mc_coefficients(self, p: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = 1.0
        k_src = p.get("route_tau_effective", p["route_tau"])
        x_src = p.get("route_x_mcr", p["route_x"])
        k = k_src.clamp_min(0.5001)
        x_raw = x_src.clamp(0.0, 0.46)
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
        p = self.param_learner(rt.static_x, rt.monthly_x)
        # Keep raw learned routing parameters for interpretability and priors, then construct
        # topology-aware effective routing parameters for MC propagation.
        p["route_tau_raw"] = p["route_tau"]
        p["route_x_raw"] = p["route_x"]
        p["route_tau_effective"] = (p["route_tau"] * rt.route_tau_factor * (1.0 + GDW_RES_ROUTE_TAU_BOOST * rt.gdw_res_gate)).clamp(0.50, 10.00)
        p["route_x_mcr"] = (p["route_x"] * rt.route_x_factor * (1.0 + GDW_RES_ROUTE_X_BOOST * rt.gdw_res_gate)).clamp(0.0, 0.46)
        p["gdw_reservoir_gate"] = rt.gdw_res_gate
        p["cryo_gate"] = rt.cryo_gate
        p["glacier_gate"] = rt.glacier_gate
        p["snow_gate"] = rt.snow_gate
        p["fast_gate"] = rt.fast_gate
        p["deep_gate"] = rt.deep_gate
        p["topo_level_n"] = rt.topo_level_n
        p["route_tau_factor"] = rt.route_tau_factor
        p["route_x_factor"] = rt.route_x_factor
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
        lc_init = rt.dynamic_landcover_at(warmup_idx)
        snow = 35.0 * (0.15 + 1.85 * lc_init["snowice_frac"])
        ice = p["ice_depth"] * lc_init["glacier_gate"]
        soil = 0.55 * p["fc"]
        upper = torch.zeros(n, dtype=DTYPE, device=device)
        middle = 0.10 * p["fc"]
        lower = 0.25 * p["fc"]
        route_in_prev = torch.zeros(n, dtype=DTYPE, device=device)
        route_out_prev = torch.zeros(n, dtype=DTYPE, device=device)
        reservoir_store = torch.zeros(n, dtype=DTYPE, device=device)

        qsim: List[torch.Tensor] = []
        if return_diag:
            raw_p_mean: List[torch.Tensor] = []
            corr_p_mean: List[torch.Tensor] = []
            pet_mean: List[torch.Tensor] = []
            aet_mean: List[torch.Tensor] = []
            snow_melt_mean: List[torch.Tensor] = []
            ice_melt_mean: List[torch.Tensor] = []
            recharge_mean: List[torch.Tensor] = []
            qquick_mean: List[torch.Tensor] = []
            qinter_mean: List[torch.Tensor] = []
            qbase_mean: List[torch.Tensor] = []
            cropland_frac_mean: List[torch.Tensor] = []
            forest_frac_mean: List[torch.Tensor] = []
            water_frac_mean: List[torch.Tensor] = []
            snowice_frac_mean: List[torch.Tensor] = []
            impervious_frac_mean: List[torch.Tensor] = []
            wetland_frac_mean: List[torch.Tensor] = []
            veg_frac_mean: List[torch.Tensor] = []
            fast_gate_mean: List[torch.Tensor] = []
            deep_gate_mean: List[torch.Tensor] = []
            cryo_gate_mean: List[torch.Tensor] = []
            snowpack_mean: List[torch.Tensor] = []
            soil_mean: List[torch.Tensor] = []
            qdepth_mean: List[torch.Tensor] = []
            route_storage: List[torch.Tensor] = []
            reservoir_capture_mean: List[torch.Tensor] = []
            reservoir_release_mean: List[torch.Tensor] = []
            reservoir_loss_mean: List[torch.Tensor] = []
            reservoir_storage_mean: List[torch.Tensor] = []
            gdw_reservoir_signal_mean: List[torch.Tensor] = []
            gdw_reservoir_gate_mean: List[torch.Tensor] = []
        area_sum = torch.sum(rt.area_km2) + EPS
        w = rt.area_km2 / area_sum

        for t in range(warmup_idx, end_idx + 1):
            pr_raw = rt.pre[t].clamp_min(0.0)
            ta = rt.temp[t]
            pet_raw = rt.pet[t].clamp_min(0.0)
            lc_t = rt.dynamic_landcover_at(t)
            veg_t = lc_t["veg_frac"]
            forest_t = lc_t["forest"]
            imperv_t = lc_t["impervious_lu"]
            barren_t = lc_t["barren_lu"]
            water_t = lc_t["water_lu"]
            snowice_t = lc_t["snowice_frac"]
            wetland_t = lc_t["wetland_lu"]
            cryo_gate_t = lc_t["cryo_gate"]
            glacier_gate_t = lc_t["glacier_gate"]
            fast_gate_t = lc_t["fast_gate"]
            deep_gate_t = lc_t["deep_gate"]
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

            ccap = p["cmax"] * (1.0 + DYN_VEG_CMAX_COEF * (veg_t - rt.veg_ref) + DYN_FOREST_CMAX_COEF * (forest_t - rt.forest_ref) - DYN_IMPERV_CMAX_COEF * imperv_t).clamp(0.55, 1.65) * (0.25 + 1.20 * veg_t + 0.35 * forest_t).clamp(0.10, 2.0)
            intercept = torch.minimum(prain, torch.clamp(ccap - canopy, min=0.0))
            canopy = _finite_clamp(canopy + intercept, 0.0, 200.0)
            ecan = torch.minimum(canopy, pet * (0.10 + 0.55 * veg_t + DYN_WATER_ET_COEF * water_t).clamp(0.04, 0.90))
            canopy = _finite_clamp(canopy - ecan, 0.0, 200.0)
            through = prain - intercept
            pet_left = torch.clamp(pet - ecan, min=0.0)

            snow = _finite_clamp(snow + psnow, 0.0, 5000.0)
            posT = torch.clamp(ta - p["tt"], min=0.0)
            melt_pot = p["ddf"] * season * posT * (0.95 + 0.20 * cryo_gate_t)
            snow_melt = torch.minimum(snow, melt_pot)
            snow = _finite_clamp(snow - snow_melt, 0.0, 5000.0)
            # Optional glacier-ice contribution is strictly gated by mapped glacier evidence.
            # Xiangjiang has zero glacier evidence and therefore cannot receive glacier melt.
            ice_exposure = glacier_gate_t * torch.sigmoid((posT - 0.2) / 1.5) * torch.sigmoid((8.0 - snow) / 4.0)
            ice_melt_pot = p["ddf_ice"] * season * posT * ice_exposure
            ice_melt = torch.minimum(ice, ice_melt_pot)
            ice = _finite_clamp(ice - ice_melt, 0.0, 50000.0)

            liquid = through + snow_melt + ice_melt
            sat = (soil / (p["fc"] + EPS)).clamp(0.0, 2.0)
            # HESS-safe regional HBV extension: frozen-soil and physiographic gates constrain runoff partitioning.
            frozen_gate = (torch.sigmoid((-ta + 0.5) / 2.0) * cryo_gate_t).clamp(0.0, 1.0)
            imperv_boost = (0.02 + 0.75 * imperv_t + 0.15 * rt.rock_frac + 0.10 * rt.thin_frac).clamp(0.0, 0.75)
            saturation_excess = torch.pow(sat.clamp(0.0, 1.0), 2.0)
            direct_fraction = (p["direct_frac"] + DYN_IMPERV_DIRECT_COEF * (imperv_t - rt.impervious_ref) + DYN_BARREN_DIRECT_COEF * (barren_t - rt.barren_ref) - DYN_FOREST_DIRECT_COEF * (forest_t - rt.forest_ref) + imperv_boost + 0.14 * fast_gate_t + 0.12 * frozen_gate + 0.10 * saturation_excess).clamp(0.0, 0.88)
            q_direct = liquid * direct_fraction
            water_to_soil = liquid - q_direct

            recharge_frac = torch.pow(sat.clamp(0.0, 1.0), beta_eff) * (1.0 - 0.55 * frozen_gate).clamp(0.08, 1.0)
            recharge = water_to_soil * recharge_frac
            soil = _finite_clamp(soil + water_to_soil - recharge, 0.0, 6000.0)
            overflow = torch.clamp(soil - p["fc"], min=0.0)
            soil = _finite_clamp(soil - overflow, 0.0, 6000.0)

            rel_et = (soil / (p["lp"] * p["fc"] + EPS)).clamp(0.0, 1.2)
            et_red = torch.pow(rel_et.clamp(0.0, 1.0), et_exp_eff)
            veg_boost = (0.55 + 0.55 * veg_t + 0.18 * forest_t + DYN_WATER_ET_COEF * water_t).clamp(0.35, 1.45)
            esoil = torch.minimum(soil, pet_left * et_red * veg_boost)
            soil = _finite_clamp(soil - esoil, 0.0, 6000.0)
            aet = ecan + esoil

            upper = _finite_clamp(upper + recharge + overflow + q_direct, 0.0, 8000.0)
            q0 = torch.minimum(upper, p["k0"] * (0.70 + 0.60 * fast_gate_t) * torch.clamp(upper - p["uzl"], min=0.0))
            upper = _finite_clamp(upper - q0, 0.0, 8000.0)
            qperc_total = torch.minimum(upper, p["kperc"] * (0.55 + 0.95 * deep_gate_t) * upper)
            upper = _finite_clamp(upper - qperc_total, 0.0, 8000.0)
            deep_split = (p["perc_deep"] * (0.65 + 0.70 * deep_gate_t)).clamp(0.05, 0.95)
            qperc_deep = qperc_total * deep_split
            qperc_mid = qperc_total - qperc_deep
            q1 = torch.minimum(upper, p["k1"] * (0.70 + 0.45 * fast_gate_t) * upper)
            upper = _finite_clamp(upper - q1, 0.0, 8000.0)
            middle = _finite_clamp(middle + qperc_mid, 0.0, 8000.0)
            qmid = torch.minimum(middle, p["k_mid"] * (0.55 + 0.50 * deep_gate_t + 0.25 * fast_gate_t) * middle)
            middle = _finite_clamp(middle - qmid, 0.0, 8000.0)
            lower = _finite_clamp(lower + qperc_deep, 0.0, 8000.0)
            lower_rel = (lower / (p["fc"] + EPS)).clamp(0.05, 3.0)
            base_nonlin = torch.pow(lower_rel, p["base_exp"] - 1.0).clamp(0.05, 3.0)
            q2 = torch.minimum(lower, p["k2"] * (0.65 + 0.70 * deep_gate_t) * base_nonlin * lower)
            lower = _finite_clamp(lower - q2, 0.0, 8000.0)

            qquick = q0 + q1
            qinter = qmid
            qbase = q2
            # Global Dam Watch reservoir control layer.
            # It conservatively attenuates the fast/intermediate reservoir-regulated fraction,
            # stores it in an internal differentiable reservoir store, and releases it gradually.
            res_signal = rt.gdw_daily_reservoir_signal[t].clamp(0.0, 1.0)
            # Time-varying gate: reservoirs become active only after their GDW Year_dam/Pre_year.
            # Missing construction years can be treated as active from START_DATE via GDW_UNKNOWN_YEAR_ACTIVE.
            res_gate = (rt.gdw_res_gate * (0.10 + 0.90 * res_signal)).clamp(0.0, 1.0)
            fast_reg_source = (qquick + 0.50 * qinter).clamp_min(0.0)
            event_gate = torch.sigmoid((fast_reg_source - qbase) / (qbase + 0.10 + EPS))
            capture_frac = (GDW_RES_CAPTURE_COEF * res_gate * event_gate).clamp(0.0, GDW_RES_MAX_CAPTURE_FRAC)
            reservoir_capture = fast_reg_source * capture_frac
            take_quick = torch.minimum(qquick, 0.80 * reservoir_capture)
            take_inter = torch.minimum(qinter, reservoir_capture - take_quick)
            reservoir_capture = (take_quick + take_inter).clamp_min(0.0)
            qquick = _finite_clamp(qquick - take_quick, 0.0, 8000.0)
            qinter = _finite_clamp(qinter - take_inter, 0.0, 8000.0)
            reservoir_store = _finite_clamp(reservoir_store + reservoir_capture, 0.0, 8000.0)
            release_rate = (GDW_RES_RELEASE_RATE * (1.0 + GDW_RES_RELEASE_ANOM_COEF * (res_signal - 0.50)) * res_gate).clamp(0.0, GDW_RES_MAX_RELEASE_RATE)
            reservoir_release = torch.minimum(reservoir_store, release_rate * reservoir_store)
            reservoir_store = _finite_clamp(reservoir_store - reservoir_release, 0.0, 8000.0)
            reservoir_loss = torch.minimum(reservoir_store, (GDW_RES_EVAP_COEF * res_gate * pet * (0.20 + rt.gdw_res_area_frac_n)).clamp_min(0.0))
            reservoir_store = _finite_clamp(reservoir_store - reservoir_loss, 0.0, 8000.0)
            qbase = _finite_clamp(qbase + reservoir_release, 0.0, 8000.0)
            qdepth = qquick + qinter + qbase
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
                    ice_melt_mean.append(torch.sum(ice_melt * w).reshape(1))
                    recharge_mean.append(torch.sum(recharge * w).reshape(1))
                    qquick_mean.append(torch.sum(qquick * w).reshape(1))
                    qinter_mean.append(torch.sum(qinter * w).reshape(1))
                    qbase_mean.append(torch.sum(qbase * w).reshape(1))
                    snowpack_mean.append(torch.sum(snow * w).reshape(1))
                    soil_mean.append(torch.sum(soil * w).reshape(1))
                    qdepth_mean.append(torch.sum(qdepth * w).reshape(1))
                    storage = k * (route_x * route_in_prev + (1.0 - route_x) * route_out_prev)
                    route_storage.append(torch.sum(storage).reshape(1))
                    reservoir_capture_mean.append(torch.sum(reservoir_capture * w).reshape(1))
                    reservoir_release_mean.append(torch.sum(reservoir_release * w).reshape(1))
                    reservoir_loss_mean.append(torch.sum(reservoir_loss * w).reshape(1))
                    reservoir_storage_mean.append(torch.sum(reservoir_store * w).reshape(1))
                    gdw_reservoir_signal_mean.append(torch.sum(res_signal * w).reshape(1))
                    gdw_reservoir_gate_mean.append(torch.sum(res_gate * w).reshape(1))
                    cropland_frac_mean.append(torch.sum(lc_t["cropland"] * w).reshape(1))
                    forest_frac_mean.append(torch.sum(forest_t * w).reshape(1))
                    water_frac_mean.append(torch.sum(water_t * w).reshape(1))
                    snowice_frac_mean.append(torch.sum(snowice_t * w).reshape(1))
                    impervious_frac_mean.append(torch.sum(imperv_t * w).reshape(1))
                    wetland_frac_mean.append(torch.sum(wetland_t * w).reshape(1))
                    veg_frac_mean.append(torch.sum(veg_t * w).reshape(1))
                    fast_gate_mean.append(torch.sum(fast_gate_t * w).reshape(1))
                    deep_gate_mean.append(torch.sum(deep_gate_t * w).reshape(1))
                    cryo_gate_mean.append(torch.sum(cryo_gate_t * w).reshape(1))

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
                "ice_melt_mean_mm_d": torch.cat(ice_melt_mean, dim=0),
                "recharge_mean_mm_d": torch.cat(recharge_mean, dim=0),
                "quickflow_mean_mm_d": torch.cat(qquick_mean, dim=0),
                "interflow_mean_mm_d": torch.cat(qinter_mean, dim=0),
                "baseflow_mean_mm_d": torch.cat(qbase_mean, dim=0),
                "cropland_frac_mean": torch.cat(cropland_frac_mean, dim=0),
                "forest_frac_mean": torch.cat(forest_frac_mean, dim=0),
                "water_frac_mean": torch.cat(water_frac_mean, dim=0),
                "snowice_frac_mean": torch.cat(snowice_frac_mean, dim=0),
                "impervious_frac_mean": torch.cat(impervious_frac_mean, dim=0),
                "wetland_frac_mean": torch.cat(wetland_frac_mean, dim=0),
                "veg_frac_mean": torch.cat(veg_frac_mean, dim=0),
                "fast_gate_mean": torch.cat(fast_gate_mean, dim=0),
                "deep_gate_mean": torch.cat(deep_gate_mean, dim=0),
                "cryo_gate_mean": torch.cat(cryo_gate_mean, dim=0),
                "snowpack_mean_mm": torch.cat(snowpack_mean, dim=0),
                "soil_water_mean_mm": torch.cat(soil_mean, dim=0),
                "qdepth_before_route_mean_mm_d": torch.cat(qdepth_mean, dim=0),
                "route_storage_m3": torch.cat(route_storage, dim=0),
                "reservoir_capture_mean_mm_d": torch.cat(reservoir_capture_mean, dim=0),
                "reservoir_release_mean_mm_d": torch.cat(reservoir_release_mean, dim=0),
                "reservoir_loss_mean_mm_d": torch.cat(reservoir_loss_mean, dim=0),
                "reservoir_storage_mean_mm": torch.cat(reservoir_storage_mean, dim=0),
                "gdw_reservoir_signal_mean": torch.cat(gdw_reservoir_signal_mean, dim=0),
                "gdw_reservoir_gate_mean": torch.cat(gdw_reservoir_gate_mean, dim=0),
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
    r = torch.sum(oa * sa) / torch.sqrt(torch.sum(oa ** 2) * torch.sum(sa ** 2) + EPS)
    # Avoid torch.std gradients at near-zero variance during early epochs.
    sim_std = torch.sqrt(torch.mean((sim - sm) ** 2) + EPS)
    obs_std = torch.sqrt(torch.mean((obs - om) ** 2) + EPS)
    alpha = sim_std / (obs_std + EPS)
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


def _signed_corr_penalty(x: torch.Tensor, y: torch.Tensor, sign: float, margin: float = 0.03) -> torch.Tensor:
    """Soft monotonic process regularizer used only as a weak prior.

    sign=+1 encourages positive association; sign=-1 encourages negative association.
    It is intentionally mild and does not force a deterministic parametric relationship.
    """
    if x.ndim != 1 or y.ndim != 1 or int(x.numel()) < 3 or int(y.numel()) != int(x.numel()):
        return torch.zeros((), dtype=DTYPE, device=x.device)
    x0 = x - torch.mean(x)
    y0 = y - torch.mean(y)
    corr = torch.sum(x0 * y0) / torch.sqrt(torch.sum(x0 ** 2) * torch.sum(y0 ** 2) + EPS)
    return torch.relu(margin - float(sign) * corr) ** 2


def process_consistency_loss(params: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Weak HESS-facing hydrological consistency constraints.

    These terms promote interpretable regionalization:
      * fast landscapes should support larger fast-flow and direct-runoff controls;
      * wet/deep-storage landscapes should support slower/deeper release;
      * routing time should increase along the DAG topology.
    """
    losses = []
    if {"fast_gate", "direct_frac", "k0", "k1"}.issubset(params):
        losses.append(_signed_corr_penalty(params["direct_frac"], params["fast_gate"], +1.0))
        losses.append(_signed_corr_penalty(params["k0"], params["fast_gate"], +1.0))
        losses.append(_signed_corr_penalty(params["k1"], params["fast_gate"], +1.0))
    if {"deep_gate", "k2", "kperc", "perc_deep"}.issubset(params):
        losses.append(_signed_corr_penalty(params["k2"], params["deep_gate"], +1.0))
        losses.append(_signed_corr_penalty(params["kperc"], params["deep_gate"], +1.0))
        losses.append(_signed_corr_penalty(params["perc_deep"], params["deep_gate"], +1.0))
    if {"topo_level_n", "route_tau_effective"}.issubset(params):
        losses.append(_signed_corr_penalty(params["route_tau_effective"], params["topo_level_n"], +1.0))
    if not losses:
        dev = next(iter(params.values())).device
        return torch.zeros((), dtype=DTYPE, device=dev)
    return torch.stack(losses).mean()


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
    gate_prior = process_consistency_loss(params)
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
        + W_GATE_PRIOR * gate_prior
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
        "route_tau_mean": float(params["route_tau_effective"].mean().detach().cpu()) if "route_tau_effective" in params else float(params["route_tau"].mean().detach().cpu()),
        "route_x_mean": float(params["route_x_effective"].mean().detach().cpu()) if "route_x_effective" in params else float(params["route_x"].mean().detach().cpu()),
        "gate_prior": float(gate_prior.detach().cpu()),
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
            score_mean = float(np.mean(scores)) if scores else -1.0e9
            score_std = float(np.std(scores)) if len(scores) > 1 else 0.0
            score = score_mean - BASIN_SCORE_STD_PENALTY * score_std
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
                    "validation_score_mean_raw": float(score_mean),
                    "validation_score_std": float(score_std),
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
                f"train_loss={avg_loss:.4f}, val_score_balanced={score:.5f}, val_std={score_std:.5f}, {val_msg}, "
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



def make_annual_process_summary(eval_df: pd.DataFrame, diag: pd.DataFrame) -> pd.DataFrame:
    d = diag.copy()
    e = eval_df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    e["Date"] = pd.to_datetime(e["Date"])
    d["year"] = d["Date"].dt.year
    e["year"] = e["Date"].dt.year
    flux_sum_cols = [
        "raw_p_mean_mm_d", "corr_p_mean_mm_d", "pet_mean_mm_d", "aet_mean_mm_d",
        "snow_melt_mean_mm_d", "ice_melt_mean_mm_d", "recharge_mean_mm_d",
        "quickflow_mean_mm_d", "interflow_mean_mm_d", "baseflow_mean_mm_d", "reservoir_capture_mean_mm_d",
        "reservoir_release_mean_mm_d", "reservoir_loss_mean_mm_d", "qdepth_before_route_mean_mm_d",
    ]
    state_mean_cols = [
        "snowpack_mean_mm", "soil_water_mean_mm", "route_storage_m3",
        "cropland_frac_mean", "forest_frac_mean", "water_frac_mean", "snowice_frac_mean", "impervious_frac_mean", "wetland_frac_mean", "veg_frac_mean",
        "fast_gate_mean", "deep_gate_mean", "cryo_gate_mean", "reservoir_storage_mean_mm",
        "gdw_reservoir_signal_mean", "gdw_reservoir_gate_mean",
    ]
    rows = []
    for y, gd in d.groupby("year"):
        ge = e[e["year"] == y]
        row = {"year": int(y), "n_days": int(len(gd))}
        for c in flux_sum_cols:
            if c in gd.columns:
                row[c.replace("_mean_mm_d", "_sum_mm")] = float(pd.to_numeric(gd[c], errors="coerce").sum())
        for c in state_mean_cols:
            if c in gd.columns:
                row[c.replace("_mean", "")] = float(pd.to_numeric(gd[c], errors="coerce").mean())
        if len(ge):
            qobs = pd.to_numeric(ge["Qobs"], errors="coerce")
            qsim = pd.to_numeric(ge["Qsim_LSTM_HBV_DAG_MCRouting"], errors="coerce")
            row["Qobs_mean_m3s"] = float(qobs.mean())
            row["Qsim_mean_m3s"] = float(qsim.mean())
            row["Qsim_Qobs_ratio"] = float(qsim.mean() / (qobs.mean() + 1.0e-12))
            row["PBIAS_percent"] = float(100.0 * (qsim.sum() - qobs.sum()) / (qobs.sum() + 1.0e-12))
        q = row.get("qdepth_before_route_sum_mm", np.nan)
        p = row.get("corr_p_sum_mm", np.nan)
        aet = row.get("aet_sum_mm", np.nan)
        base = row.get("baseflow_sum_mm", np.nan)
        quick = row.get("quickflow_sum_mm", np.nan)
        inter = row.get("interflow_sum_mm", np.nan)
        if np.isfinite(q) and np.isfinite(p):
            row["runoff_coeff_qdepth_over_p"] = float(q / (p + 1.0e-12))
        if np.isfinite(aet) and np.isfinite(p):
            row["aet_over_p"] = float(aet / (p + 1.0e-12))
        if np.isfinite(base) and np.isfinite(q):
            row["baseflow_fraction"] = float(base / (q + 1.0e-12))
        if np.isfinite(quick) and np.isfinite(q):
            row["quickflow_fraction"] = float(quick / (q + 1.0e-12))
        if np.isfinite(inter) and np.isfinite(q):
            row["interflow_fraction"] = float(inter / (q + 1.0e-12))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def save_outputs(model: MultiBasinLSTMHBVModel, forcings: Sequence[ForcingPack], hist: pd.DataFrame, device: torch.device) -> None:
    log("Running final continuous TRG-dHBV-DAG-DAG-MCRouting simulation with diagnostics...")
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
        "token_dim": TOKEN_DIM,
        "prototype_count": PROTOTYPE_COUNT,
        "basin_embed_dim": 0,
        "optimizer": "AdamW + ReduceLROnPlateau(block mean validation score)",
        "mechanism_core": "attribute_conditioned_trg_dhbv_dag_with_annual_dynamic_clcd_lucc_and_gdw_reservoir_control",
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
        gate_summary = pd.DataFrame({
            "GRIDCODE": forc.basin_ids,
            "basin_key": forc.cfg.key,
            "cryo_gate": rt.cryo_gate.detach().cpu().numpy(),
            "glacier_gate": rt.glacier_gate.detach().cpu().numpy(),
            "fast_gate": rt.fast_gate.detach().cpu().numpy(),
            "deep_gate": rt.deep_gate.detach().cpu().numpy(),
            "topo_level_n": rt.topo_level_n.detach().cpu().numpy(),
            "route_tau_factor": rt.route_tau_factor.detach().cpu().numpy(),
            "route_x_factor": rt.route_x_factor.detach().cpu().numpy(),
            "gdw_reservoir_gate": rt.gdw_res_gate.detach().cpu().numpy(),
            "gdw_res_count": rt.gdw_res_count.detach().cpu().numpy(),
            "gdw_res_area_km2": rt.gdw_res_area_km2.detach().cpu().numpy(),
            "gdw_res_area_frac": rt.gdw_res_area_frac.detach().cpu().numpy(),
            "gdw_dor_proxy_n": rt.gdw_dor_proxy_n.detach().cpu().numpy(),
        })
        # Include full local-GDW attributes used by the reservoir-control layer for auditability.
        for _c in GDW_STATIC_FEATURES + GDW_STATIC_FEATURE_NORM_COLS:
            if _c in forc.static_df.columns and _c not in gate_summary.columns:
                gate_summary[_c] = pd.to_numeric(forc.static_df[_c], errors="coerce").fillna(0.0).values
        gate_summary.to_csv(os.path.join(bdir, f"subbasin_gate_summary_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        rt.dynamic_lucc_yearly_dataframe().to_csv(os.path.join(bdir, f"dynamic_lucc_yearly_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        if isinstance(forc.gdw_reservoir_catalog, pd.DataFrame):
            forc.gdw_reservoir_catalog.to_csv(os.path.join(bdir, f"gdw_reservoir_catalog_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        if isinstance(forc.gdw_subbasin_reservoir_table, pd.DataFrame):
            forc.gdw_subbasin_reservoir_table.to_csv(os.path.join(bdir, f"gdw_subbasin_reservoir_summary_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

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
            "ice_melt_mean_mm_d": tensor_np(out.get("ice_melt_mean_mm_d", torch.zeros_like(out["snow_melt_mean_mm_d"]))),
            "recharge_mean_mm_d": tensor_np(out["recharge_mean_mm_d"]),
            "quickflow_mean_mm_d": tensor_np(out["quickflow_mean_mm_d"]),
            "interflow_mean_mm_d": tensor_np(out["interflow_mean_mm_d"]),
            "baseflow_mean_mm_d": tensor_np(out["baseflow_mean_mm_d"]),
            "cropland_frac_mean": tensor_np(out["cropland_frac_mean"]),
            "forest_frac_mean": tensor_np(out["forest_frac_mean"]),
            "water_frac_mean": tensor_np(out["water_frac_mean"]),
            "snowice_frac_mean": tensor_np(out["snowice_frac_mean"]),
            "impervious_frac_mean": tensor_np(out["impervious_frac_mean"]),
            "wetland_frac_mean": tensor_np(out["wetland_frac_mean"]),
            "veg_frac_mean": tensor_np(out["veg_frac_mean"]),
            "fast_gate_mean": tensor_np(out["fast_gate_mean"]),
            "deep_gate_mean": tensor_np(out["deep_gate_mean"]),
            "cryo_gate_mean": tensor_np(out["cryo_gate_mean"]),
            "snowpack_mean_mm": tensor_np(out["snowpack_mean_mm"]),
            "soil_water_mean_mm": tensor_np(out["soil_water_mean_mm"]),
            "qdepth_before_route_mean_mm_d": tensor_np(out["qdepth_before_route_mean_mm_d"]),
            "route_storage_m3": tensor_np(out["route_storage_m3"]),
            "reservoir_capture_mean_mm_d": tensor_np(out["reservoir_capture_mean_mm_d"]),
            "reservoir_release_mean_mm_d": tensor_np(out["reservoir_release_mean_mm_d"]),
            "reservoir_loss_mean_mm_d": tensor_np(out["reservoir_loss_mean_mm_d"]),
            "reservoir_storage_mean_mm": tensor_np(out["reservoir_storage_mean_mm"]),
            "gdw_reservoir_signal_mean": tensor_np(out["gdw_reservoir_signal_mean"]),
            "gdw_reservoir_gate_mean": tensor_np(out["gdw_reservoir_gate_mean"]),
        })
        diag.to_csv(os.path.join(bdir, f"water_balance_daily_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        diag[["Date", "snowpack_mean_mm", "soil_water_mean_mm", "reservoir_storage_mean_mm"]].to_csv(os.path.join(bdir, f"hbv_storage_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        annual = make_annual_process_summary(eval_df, diag)
        annual.to_csv(os.path.join(bdir, f"annual_process_signature_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")

        periods = {"calibration": (CAL_START, CAL_END), "validation": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}
        for period_name, (s, e) in periods.items():
            met = compute_metrics_for_period(period_name, dates, qobs, qsim, s, e)
            met["model_name"] = "TRG-dHBV-DAG-LUCCdyn"
            met["model_type"] = "dynamic_lucc_transferable_regime_gated_differentiable_hbv_ai"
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
            "mean_ice_melt_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "ice_melt_mean_mm_d"].mean()),
            "mean_quickflow_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "quickflow_mean_mm_d"].mean()),
            "mean_interflow_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "interflow_mean_mm_d"].mean()),
            "mean_baseflow_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "baseflow_mean_mm_d"].mean()),
            "mean_reservoir_capture_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "reservoir_capture_mean_mm_d"].mean()),
            "mean_reservoir_release_mm_d_calibration": float(diag.loc[(dates >= pd.Timestamp(CAL_START)) & (dates <= pd.Timestamp(CAL_END)), "reservoir_release_mean_mm_d"].mean()),
            "gdw_reservoir_available": bool(forc.gdw_reservoir_available),
            "gdw_regulated_subbasins": int((gate_summary["gdw_reservoir_gate"] > 0).sum()),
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
        ax1.set_title(f"TRG-dHBV-DAG training history ({key})")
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

def save_gdw_preflight_outputs(forcings: Sequence[ForcingPack]) -> None:
    """Write GDW mapping outputs without training; used by the PowerShell `gdwcheck` action."""
    ensure_dir(OUT_DIR)
    rows = []
    for forc in forcings:
        bdir = os.path.join(OUT_DIR, forc.cfg.key)
        ensure_dir(bdir)
        catalog = forc.gdw_reservoir_catalog if isinstance(forc.gdw_reservoir_catalog, pd.DataFrame) else pd.DataFrame()
        summary = forc.gdw_subbasin_reservoir_table if isinstance(forc.gdw_subbasin_reservoir_table, pd.DataFrame) else pd.DataFrame()
        catalog.to_csv(os.path.join(bdir, f"gdw_barrier_assignment_catalog_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        summary.to_csv(os.path.join(bdir, f"gdw_subbasin_reservoir_summary_{forc.cfg.key}.csv"), index=False, encoding="utf-8-sig")
        barrier_count = int(pd.to_numeric(summary.get("gdw_barrier_count", 0), errors="coerce").fillna(0).sum()) if not summary.empty else 0
        res_count = int(pd.to_numeric(summary.get("gdw_res_count", 0), errors="coerce").fillna(0).sum()) if not summary.empty else 0
        regulated = int((pd.to_numeric(summary.get("gdw_barrier_count", 0), errors="coerce").fillna(0) > 0).sum()) if not summary.empty else 0
        rows.append({
            "basin_key": forc.cfg.key,
            "gdw_available": bool(forc.gdw_reservoir_available),
            "assigned_barriers": barrier_count,
            "assigned_reservoirs": res_count,
            "regulated_subbasins": regulated,
            "catalog_rows": int(len(catalog)),
        })
    report = {"model_version": MODEL_VERSION, "cache_schema": GDW_CACHE_SCHEMA, "basins": rows}
    with open(os.path.join(OUT_DIR, "gdw_preflight_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "gdw_preflight_summary.csv"), index=False, encoding="utf-8-sig")
    log(f"GDW preflight outputs written to {OUT_DIR}: {rows}")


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
        f"start_epoch={EARLY_STOP_START_EPOCH}, max_gpu_fraction={MAX_GPU_MEMORY_FRACTION}, "
        f"plot_outputs={PLOT_OUTPUTS}, token_dim={TOKEN_DIM}, prototype_count={PROTOTYPE_COUNT}, basin_score_std_penalty={BASIN_SCORE_STD_PENALTY}, gate_prior={W_GATE_PRIOR}"
    )
    log(f"Dynamic LUCC: use={USE_DYNAMIC_LUCC}, required={DYNAMIC_LUCC_REQUIRED}, mode={DYNAMIC_LUCC_MODE}, path={DYNAMIC_LUCC_PATH}")
    log(f"Global Dam Watch reservoirs: use={USE_GDW_RESERVOIR}, required={GDW_RESERVOIR_REQUIRED}, fail_if_zero={GDW_FAIL_IF_ZERO}, root={GDW_ROOT_DIR}, barriers={GDW_BARRIERS_SHP_PATH}, txt={GDW_BARRIERS_TXT_PATH}, cache={GDW_CACHE_DIR}, tolerance_m={GDW_POINT_TOLERANCE_M}, year_dynamic={GDW_USE_YEAR_DYNAMIC_SIGNAL}, quality_max={GDW_QUALITY_MAX}, preflight_only={GDW_PREFLIGHT_ONLY}")
    write_status("RUNNING initializing")
    if GDW_PREFLIGHT_ONLY:
        # GIS-only check: do not read CMFD/PET/Qobs/static tables and do not construct the model.
        # This isolates CRS/spatial-assignment bugs and makes `-Action gdwcheck` fast and auditable.
        run_gdw_preflight_only()
        write_status("FINISHED_GDW_PREFLIGHT")
        log("GDW preflight finished successfully; forcing preparation and training were not started.")
        return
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
