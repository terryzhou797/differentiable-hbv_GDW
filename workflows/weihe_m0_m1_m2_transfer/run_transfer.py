from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("KMP_WARNINGS", "0")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import numpy as np
import pandas as pd
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_ROOT = Path(__file__).resolve().parent
WORKFLOW_SLUG = "weihe_m0_m1_m2_transfer"


def path_from_env(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default))).expanduser().resolve()


RUN_ROOT = path_from_env("WEIHE_TRANSFER_ROOT", REPOSITORY_ROOT / "runs" / WORKFLOW_SLUG)
OUT_DIR = RUN_ROOT / "outputs"
PREPARED_DIR = OUT_DIR / "prepared_inputs"
LOG_DIR = RUN_ROOT / "logs"

PREPARE_INPUTS_SCRIPT = WORKFLOW_ROOT / "prepare_inputs.py"
WEIHE_DATA_ROOT = path_from_env("WEIHE_DATA_ROOT", REPOSITORY_ROOT / "data" / "raw" / "weihe")
WEIHE_SUBBASIN_SHP = path_from_env(
    "WEIHE_SUBBASIN_SHP_PATH", WEIHE_DATA_ROOT / "GIS" / "image" / "weihe_subbasins.shp"
)
WEIHE_DYNAMIC_LUCC_PATH = path_from_env(
    "WEIHE_DYNAMIC_LUCC_PATH", WEIHE_DATA_ROOT / "weihe_clcd_lucc_fraction_yearly_wide.csv"
)
WEIHE_GLEAM_PET_PATH = path_from_env(
    "WEIHE_GLEAM_PET_PATH", WEIHE_DATA_ROOT / "meteo" / "GLEAM_PET_weihe_subbasins.csv"
)

START_DATE = "1980-01-01"
END_DATE = "2009-12-31"
EVAL_START = "1981-01-01"
EVAL_END = "2009-12-31"


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "M0": {
        "label": "M0 static-LUCC",
        "model_type": "static_lucc_no_gdw_lstm_hbv_dag_mcrouting",
        "source_slug": "yangtze_m0_static_lucc",
        "target_slug": "weihe_m0_static_lucc",
        "script": REPOSITORY_ROOT / "models" / "yangtze_m0_static_lucc" / "model.py",
        "source_run": REPOSITORY_ROOT / "results" / "source_basins" / "yangtze_m0_static_lucc",
        "best_state": path_from_env(
            "M0_CHECKPOINT",
            REPOSITORY_ROOT / "checkpoints" / "yangtze_m0_static_lucc" / "best_model_state.pt",
        ),
        "dynamic_lucc": False,
        "gdw": False,
        "env": {
            "LSTM_HIDDEN_SIZE": "48",
            "BASIN_EMBED_DIM": "4",
        },
        "target_embedding": "mean_source_basin_embedding",
    },
    "M1": {
        "label": "M1 dynamic-LUCC",
        "model_type": "dynamic_lucc_trg_dhbv_dag_mcrouting",
        "source_slug": "yangtze_m1_dynamic_lucc",
        "target_slug": "weihe_m1_dynamic_lucc",
        "script": REPOSITORY_ROOT / "models" / "yangtze_m1_dynamic_lucc" / "model.py",
        "source_run": REPOSITORY_ROOT / "results" / "source_basins" / "yangtze_m1_dynamic_lucc",
        "best_state": path_from_env(
            "M1_CHECKPOINT",
            REPOSITORY_ROOT / "checkpoints" / "yangtze_m1_dynamic_lucc" / "best_model_state.pt",
        ),
        "dynamic_lucc": True,
        "gdw": False,
        "env": {
            "LSTM_HIDDEN_SIZE": "64",
            "TOKEN_DIM": "10",
            "PROTOTYPE_COUNT": "5",
            "STATIC_ENCODER_HIDDEN": "96",
        },
        "target_embedding": "none_attribute_conditioned",
    },
    "M2": {
        "label": "M2 dynamic-LUCC+GDW",
        "model_type": "dynamic_lucc_gdw_trg_dhbv_dag_mcrouting",
        "source_slug": "yangtze_m2_dynamic_lucc_gdw",
        "target_slug": "weihe_m2_dynamic_lucc_gdw",
        "script": REPOSITORY_ROOT / "models" / "yangtze_m2_dynamic_lucc_gdw" / "model.py",
        "source_run": REPOSITORY_ROOT / "results" / "source_basins" / "yangtze_m2_dynamic_lucc_gdw",
        "best_state": path_from_env(
            "M2_CHECKPOINT",
            REPOSITORY_ROOT / "checkpoints" / "yangtze_m2_dynamic_lucc_gdw" / "best_model_state.pt",
        ),
        "dynamic_lucc": True,
        "gdw": True,
        "env": {
            "LSTM_HIDDEN_SIZE": "64",
            "TOKEN_DIM": "10",
            "PROTOTYPE_COUNT": "5",
            "STATIC_ENCODER_HIDDEN": "96",
        },
        "target_embedding": "none_attribute_conditioned",
    },
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "run_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def norm_path(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configure_common_environment(model_key: str, spec: Dict[str, Any], model_out: Path) -> None:
    target_slug = spec["target_slug"]
    env = {
        "START_DATE": START_DATE,
        "END_DATE": END_DATE,
        "CAL_START": EVAL_START,
        "CAL_END": "1990-12-31",
        "VAL_START": "1991-01-01",
        "VAL_END": "2000-12-31",
        "TEST_START": "2001-01-01",
        "TEST_END": END_DATE,
        "DEVICE_MODE": "auto",
        "LOCAL_WARMUP_DAYS": "180",
        "EVAL_WARMUP_DAYS": "365",
        "RUN_ROOT": norm_path(RUN_ROOT / target_slug),
        "OUT_DIR": norm_path(model_out),
        "CHECKPOINT_DIR": norm_path(RUN_ROOT / target_slug / "checkpoints"),
        "LOG_DIR": norm_path(RUN_ROOT / target_slug / "logs"),
        "STATUS_DIR": norm_path(RUN_ROOT / target_slug / "status"),
        "RESUME": "0",
        "PLOT_OUTPUTS": "0",
        "STRICT_ROUTING": "1",
        "MAX_GPU_MEMORY_FRACTION": "0.62",
        "TORCH_NUM_THREADS": "8",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "USE_DYNAMIC_LUCC": "1" if spec["dynamic_lucc"] else "0",
        "DYNAMIC_LUCC_REQUIRED": "1" if spec["dynamic_lucc"] else "0",
        "DYNAMIC_LUCC_MODE": "linear",
        "DYNAMIC_LUCC_PATH": norm_path(WEIHE_DYNAMIC_LUCC_PATH),
        "USE_GDW_RESERVOIR": "1" if spec["gdw"] else "0",
        "GDW_RESERVOIR_REQUIRED": "0",
        "GDW_FAIL_IF_ZERO": "0",
        "GDW_ALLOW_ZERO_CACHE": "1",
        "GDW_REFRESH_CACHE": "0",
        "GDW_CACHE_DIR": norm_path(RUN_ROOT / target_slug / "gdw_cache"),
        "ALLOW_KMP_DUPLICATE_RUNTIME": "1",
        "KMP_DUPLICATE_LIB_OK": "TRUE",
    }
    env.update(spec.get("env", {}))
    os.environ.update(env)


def import_transfer_helpers():
    return import_module(PREPARE_INPUTS_SCRIPT, "weihe_transfer_helpers_m012")


def prepare_weihe_inputs(helper) -> Dict[str, str]:
    cfg = helper.OneClickConfig()
    cfg.run_root = norm_path(RUN_ROOT)
    cfg.out_dir = norm_path(OUT_DIR)
    cfg.pet = norm_path(WEIHE_GLEAM_PET_PATH)
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    prep = helper.maybe_copy_or_prepare_static_inputs(cfg, str(PREPARED_DIR))
    with (PREPARED_DIR / "prepared_paths.json").open("w", encoding="utf-8") as f:
        json.dump(prep, f, ensure_ascii=False, indent=2)
    return prep


def basin_config_for_module(module, prepared: Dict[str, str], helper_config) -> Any:
    values = {
        "key": "weihe",
        "display_name": "Weihe-Huaxian",
        "qobs_path": prepared["qobs"],
        "cmfd_path": prepared["cmfd"],
        "pet_candidates": [prepared["pet"]],
        "lucc_path": prepared["lucc"],
        "soil_path": prepared["soil"],
        "elev_path": prepared["elev"],
        "fa_path": prepared["fa"],
        "falog_path": prepared["falog"],
        "slope_path": prepared["slope"],
        "twi_path": prepared["twi"],
        "ndvi_mean_path": prepared["ndvi_mean"],
        "ndvi_amp_path": prepared["ndvi_amp"],
        "ndvi_trend_path": prepared["ndvi_trend"],
        "routing_path": prepared["routing"],
        "subbasin_shp_path": norm_path(WEIHE_SUBBASIN_SHP),
        "outlet_gridcode": int(helper_config.outlet_gridcode),
        "outlet_name": helper_config.outlet_name,
    }
    allowed = {f.name for f in dataclasses.fields(module.BasinConfig)}
    return module.BasinConfig(**{k: v for k, v in values.items() if k in allowed})


def load_state(model: torch.nn.Module, spec: Dict[str, Any], model_key: str, device: torch.device) -> Dict[str, Any]:
    path = Path(spec["best_state"])
    log(f"[{model_key}] Loading state: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    elif isinstance(payload, dict):
        state = payload
    else:
        raise RuntimeError(f"Unsupported checkpoint payload type for {model_key}: {type(payload)}")

    notes: Dict[str, Any] = {"checkpoint_path": norm_path(path), "adapted_keys": []}
    model_state = model.state_dict()
    emb_key = "param_learner.basin_embedding.weight"
    if emb_key in state and emb_key in model_state and tuple(state[emb_key].shape) != tuple(model_state[emb_key].shape):
        src = state[emb_key].detach().to(device=device, dtype=model_state[emb_key].dtype)
        target_shape = tuple(model_state[emb_key].shape)
        state[emb_key] = src.mean(dim=0, keepdim=True).repeat(target_shape[0], 1)
        notes["adapted_keys"].append(
            {
                "key": emb_key,
                "source_shape": list(src.shape),
                "target_shape": list(target_shape),
                "method": "mean of source-basin embeddings for the Weihe target basin",
            }
        )
        log(f"[{model_key}] Adapted basin embedding {tuple(src.shape)} -> {target_shape} by source mean.")

    model.load_state_dict(state, strict=True)
    log(f"[{model_key}] State loaded with strict=True after documented adaptations={len(notes['adapted_keys'])}.")
    return notes


def to_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def extract_qobs(forcing) -> np.ndarray:
    q = forcing.qobs
    if isinstance(q, pd.DataFrame):
        for col in ["qobs_m3s", "Qobs", "Qobs_Huaxian_m3s", "q_m3s", "discharge", "flow"]:
            if col in q.columns:
                return pd.to_numeric(q[col], errors="coerce").to_numpy(float)
        numeric_cols = [c for c in q.columns if c != "Date" and pd.api.types.is_numeric_dtype(q[c])]
        if numeric_cols:
            return pd.to_numeric(q[numeric_cols[0]], errors="coerce").to_numpy(float)
        non_date = [c for c in q.columns if c != "Date"]
        if non_date:
            return pd.to_numeric(q[non_date[0]], errors="coerce").to_numpy(float)
        raise ValueError("Qobs DataFrame contains no discharge column.")
    if isinstance(q, pd.Series):
        return pd.to_numeric(q, errors="coerce").to_numpy(float)
    arr = np.asarray(q)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        # Defensive fallback for tables stored as ndarray with date-like first column.
        arr = arr[:, -1]
    return pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(float)


def calc_metrics(qobs: np.ndarray, qsim: np.ndarray) -> Dict[str, float]:
    obs = np.asarray(qobs, dtype=float)
    sim = np.asarray(qsim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs = obs[mask]
    sim = sim[mask]
    if len(obs) == 0:
        return {
            "N_valid_days": 0,
            "NSE": np.nan,
            "KGE": np.nan,
            "Pearson_R": np.nan,
            "RMSE_m3s": np.nan,
            "MAE_m3s": np.nan,
            "PBIAS_percent": np.nan,
            "Qobs_mean_m3s": np.nan,
            "Qsim_mean_m3s": np.nan,
            "Qsim_Qobs_mean_ratio": np.nan,
        }
    den = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = 1.0 - float(np.sum((sim - obs) ** 2)) / den if den > 0 else np.nan
    r = float(np.corrcoef(obs, sim)[0, 1]) if len(obs) > 1 and np.std(obs) > 0 and np.std(sim) > 0 else np.nan
    alpha = float(np.std(sim) / (np.std(obs) + 1.0e-12))
    beta = float(np.mean(sim) / (np.mean(obs) + 1.0e-12))
    kge = 1.0 - float(np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)) if np.isfinite(r) else np.nan
    return {
        "N_valid_days": int(len(obs)),
        "NSE": nse,
        "KGE": kge,
        "Pearson_R": r,
        "RMSE_m3s": float(np.sqrt(np.mean((sim - obs) ** 2))),
        "MAE_m3s": float(np.mean(np.abs(sim - obs))),
        "PBIAS_percent": float(100.0 * np.sum(sim - obs) / (np.sum(obs) + 1.0e-12)),
        "Qobs_mean_m3s": float(np.mean(obs)),
        "Qsim_mean_m3s": float(np.mean(sim)),
        "Qsim_Qobs_mean_ratio": float(np.mean(sim) / (np.mean(obs) + 1.0e-12)),
    }


def metrics_for_period(model_key: str, spec: Dict[str, Any], dates, qobs, qsim, period: str, start: str, end: str) -> Dict[str, Any]:
    d = pd.DatetimeIndex(dates)
    mask = (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
    row = {
        "model_key": model_key,
        "model_name": spec["label"],
        "model_type": spec["model_type"],
        "source_slug": spec["source_slug"],
        "target_slug": spec["target_slug"],
        "basin_key": "weihe",
        "basin_name": "Weihe",
        "station": "Huaxian",
        "period": period,
        "start": start,
        "end": end,
    }
    row.update(calc_metrics(np.asarray(qobs)[mask], np.asarray(qsim)[mask]))
    return row


def tensor_table(values: Dict[str, torch.Tensor], basin_ids: Iterable[int], basin_key: str) -> pd.DataFrame:
    ids = list(basin_ids)
    df = pd.DataFrame({"GRIDCODE": ids, "basin_key": basin_key})
    n = len(ids)
    for key, value in values.items():
        if not isinstance(value, torch.Tensor):
            continue
        arr = to_np(value)
        if arr.ndim == 1 and arr.shape[0] == n:
            df[key] = arr
    return df


def save_model_outputs(module, model, forcing, out: Dict[str, torch.Tensor], spec: Dict[str, Any], model_key: str, model_out: Path) -> Dict[str, Any]:
    model_out.mkdir(parents=True, exist_ok=True)
    rt = model.runtimes[0]
    dates = pd.DatetimeIndex(pd.to_datetime(forcing.dates))
    qobs = extract_qobs(forcing)
    qsim = to_np(out["qsim_m3s"]).astype(float)

    hydro = pd.DataFrame(
        {
            "Date": dates,
            "Qobs_Huaxian_m3s": qobs,
            "Qsim_m3s": qsim,
            "model_key": model_key,
            "model_name": spec["label"],
            "basin_key": "weihe",
            "station": "Huaxian",
            "outlet_gridcode": int(forcing.outlet_gridcode),
        }
    )
    hydro.to_csv(model_out / f"qsim_qobs_weihe_huaxian_{model_key}.csv", index=False, encoding="utf-8-sig")

    periods = {
        "transfer_full_1980_2009": ("1980-01-01", "2009-12-31"),
        "transfer_eval_1981_2009_after_1yr_warmup": ("1981-01-01", "2009-12-31"),
        "transfer_1981_1990": ("1981-01-01", "1990-12-31"),
        "transfer_1991_2000": ("1991-01-01", "2000-12-31"),
        "transfer_2001_2009": ("2001-01-01", "2009-12-31"),
    }
    metrics = pd.DataFrame(
        [metrics_for_period(model_key, spec, dates, qobs, qsim, p, s, e) for p, (s, e) in periods.items()]
    )
    metrics.to_csv(model_out / f"metrics_periods_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")

    diag_cols: Dict[str, Any] = {"Date": dates}
    for key, value in out.items():
        if isinstance(value, torch.Tensor):
            arr = to_np(value)
            if arr.ndim == 1 and arr.shape[0] == len(dates):
                diag_cols[key] = arr
    diag = pd.DataFrame(diag_cols)
    diag.to_csv(model_out / f"water_balance_daily_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")

    params = tensor_table(out.get("params", {}), forcing.basin_ids, "weihe")
    params.to_csv(model_out / f"subbasin_parameters_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")

    routing = pd.DataFrame({"GRIDCODE": forcing.basin_ids, "basin_key": "weihe"})
    for key in ["route_tau", "route_x_effective", "route_c0", "route_c1", "route_c2"]:
        if key in out:
            arr = to_np(out[key])
            if arr.ndim == 1 and arr.shape[0] == len(forcing.basin_ids):
                routing[key] = arr
    routing.to_csv(model_out / f"routing_parameters_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")

    if hasattr(rt, "routing_topology_dataframe"):
        rt.routing_topology_dataframe().to_csv(model_out / f"routing_topology_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")
    if hasattr(rt, "dynamic_lucc_yearly_dataframe"):
        rt.dynamic_lucc_yearly_dataframe().to_csv(model_out / f"dynamic_lucc_yearly_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")
    gdw_summary_path = getattr(forcing, "gdw_subbasin_summary_path", None)
    if gdw_summary_path and Path(gdw_summary_path).exists():
        shutil.copy2(gdw_summary_path, model_out / f"gdw_subbasin_reservoir_summary_weihe_{model_key}.csv")
    gdw_catalog_path = getattr(forcing, "gdw_catalog_path", None)
    if gdw_catalog_path and Path(gdw_catalog_path).exists():
        shutil.copy2(gdw_catalog_path, model_out / f"gdw_reservoir_catalog_weihe_{model_key}.csv")

    if hasattr(module, "make_annual_process_summary"):
        try:
            annual = module.make_annual_process_summary(
                hydro.rename(columns={"Qobs_Huaxian_m3s": "Qobs", "Qsim_m3s": "Qsim_LSTM_HBV_DAG_MCRouting"}),
                diag,
            )
            annual.to_csv(model_out / f"annual_process_signature_weihe_{model_key}.csv", index=False, encoding="utf-8-sig")
        except Exception as exc:
            log(f"[{model_key}] Annual process summary skipped: {exc}")

    eval_row = metrics[metrics["period"] == "transfer_eval_1981_2009_after_1yr_warmup"].iloc[0]
    summary = {
        "model_key": model_key,
        "model_name": spec["label"],
        "model_type": spec["model_type"],
        "source_slug": spec["source_slug"],
        "target_slug": spec["target_slug"],
        "source_run": norm_path(spec["source_run"]),
        "model_script": norm_path(spec["script"]),
        "best_state": norm_path(spec["best_state"]),
        "dynamic_lucc_requested": bool(spec["dynamic_lucc"]),
        "dynamic_lucc_available": bool(getattr(forcing, "dynamic_lucc_available", False)),
        "dynamic_lucc_path": norm_path(WEIHE_DYNAMIC_LUCC_PATH) if spec["dynamic_lucc"] else "",
        "dynamic_lucc_years": [
            int(np.min(forcing.lucc_years)),
            int(np.max(forcing.lucc_years)),
        ]
        if hasattr(forcing, "lucc_years")
        else [],
        "gdw_requested": bool(spec["gdw"]),
        "gdw_reservoir_available": bool(getattr(forcing, "gdw_reservoir_available", False)),
        "gdw_regulated_subbasins": int((params.get("gdw_reservoir_gate", pd.Series(dtype=float)) > 0).sum())
        if "gdw_reservoir_gate" in params.columns
        else 0,
        "target_embedding": spec.get("target_embedding", ""),
        "common_subbasins_used": int(len(forcing.basin_ids)),
        "routing_reaches_used": int(getattr(rt.routing, "n_reaches", len(forcing.basin_ids) - 1)),
        "routing_topology_levels": int(getattr(rt.routing, "n_levels", np.nan)),
        "total_area_km2": float(np.sum(forcing.area_km2)),
        "eval_NSE": float(eval_row["NSE"]),
        "eval_KGE": float(eval_row["KGE"]),
        "eval_R": float(eval_row["Pearson_R"]),
        "eval_PBIAS_percent": float(eval_row["PBIAS_percent"]),
        "eval_Qsim_Qobs_mean_ratio": float(eval_row["Qsim_Qobs_mean_ratio"]),
    }
    with (model_out / f"run_summary_weihe_{model_key}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_model(model_key: str, spec: Dict[str, Any], prepared: Dict[str, str], helper_config) -> Dict[str, Any]:
    model_out = OUT_DIR / spec["target_slug"]
    configure_common_environment(model_key, spec, model_out)
    module = import_module(Path(spec["script"]), f"weihe_transfer_{model_key.lower()}_module")
    module.configure_torch_runtime()
    device = module.get_device()
    log(f"[{model_key}] Using device={device}, torch_threads={torch.get_num_threads()}")
    cfg = basin_config_for_module(module, prepared, helper_config)
    forcing = module.build_forcing_pack(cfg, basin_index=0)
    model = module.MultiBasinLSTMHBVModel([forcing], device=device).to(device)
    load_notes = load_state(model, spec, model_key, device)
    log(f"[{model_key}] Running direct transfer simulation...")
    with torch.no_grad():
        out = model.forward_basin_range(0, 0, len(forcing.dates) - 1, 0, return_diag=True)
    summary = save_model_outputs(module, model, forcing, out, spec, model_key, model_out)
    summary["load_notes"] = load_notes
    with (model_out / f"run_summary_weihe_{model_key}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log(
        f"[{model_key}] 1981-2009: NSE={summary['eval_NSE']:.4f}, "
        f"KGE={summary['eval_KGE']:.4f}, R={summary['eval_R']:.4f}, "
        f"PBIAS={summary['eval_PBIAS_percent']:+.2f}%"
    )
    return summary


def combine_outputs(summaries: list[Dict[str, Any]]) -> None:
    metrics = []
    hydro = []
    for model_key in MODEL_SPECS:
        model_out = OUT_DIR / MODEL_SPECS[model_key]["target_slug"]
        metrics.append(pd.read_csv(model_out / f"metrics_periods_weihe_{model_key}.csv"))
        h = pd.read_csv(model_out / f"qsim_qobs_weihe_huaxian_{model_key}.csv")
        hydro.append(h)
    metrics_df = pd.concat(metrics, ignore_index=True, sort=False)
    metrics_df.to_csv(OUT_DIR / "metrics_periods_weihe_m0_m1_m2_transfer.csv", index=False, encoding="utf-8-sig")
    with (OUT_DIR / "metrics_periods_weihe_m0_m1_m2_transfer.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_df.to_dict("records"), f, ensure_ascii=False, indent=2)

    m0_out = OUT_DIR / MODEL_SPECS["M0"]["target_slug"]
    base = pd.read_csv(m0_out / "qsim_qobs_weihe_huaxian_M0.csv")[["Date", "Qobs_Huaxian_m3s"]]
    for model_key in MODEL_SPECS:
        model_out = OUT_DIR / MODEL_SPECS[model_key]["target_slug"]
        h = pd.read_csv(model_out / f"qsim_qobs_weihe_huaxian_{model_key}.csv")
        base[f"Qsim_{model_key}_m3s"] = h["Qsim_m3s"].values
    base.to_csv(OUT_DIR / "qsim_qobs_weihe_huaxian_m0_m1_m2_transfer.csv", index=False, encoding="utf-8-sig")

    summary = {
        "run_type": WORKFLOW_SLUG,
        "run_root": norm_path(RUN_ROOT),
        "date_range": [START_DATE, END_DATE],
        "eval_period": [EVAL_START, EVAL_END],
        "target_basin": "Weihe-Huaxian",
        "dynamic_lucc_path": norm_path(WEIHE_DYNAMIC_LUCC_PATH),
        "models": summaries,
    }
    with (OUT_DIR / "run_summary_weihe_m0_m1_m2_transfer.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    helper = import_transfer_helpers()
    helper_config = helper.OneClickConfig()
    helper_config.run_root = norm_path(RUN_ROOT)
    helper_config.out_dir = norm_path(OUT_DIR)
    helper_config.pet = norm_path(WEIHE_GLEAM_PET_PATH)
    log("Preparing Weihe inputs...")
    prepared = prepare_weihe_inputs(helper)
    summaries = []
    for model_key, spec in MODEL_SPECS.items():
        summaries.append(run_model(model_key, spec, prepared, helper_config))
    combine_outputs(summaries)
    stale_error = OUT_DIR / f"run_error_{WORKFLOW_SLUG}.txt"
    if stale_error.exists():
        stale_error.unlink()
    log(f"All outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUT_DIR / f"run_error_{WORKFLOW_SLUG}.txt").open("w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise
