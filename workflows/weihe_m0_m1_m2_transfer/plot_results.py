from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_SLUG = "weihe_m0_m1_m2_transfer"
RUN = Path(
    os.getenv("WEIHE_REFERENCE_ROOT", str(REPOSITORY_ROOT / "runs" / WORKFLOW_SLUG))
).expanduser().resolve()
OUT = RUN / "analysis"
FIG_DIR = OUT / "figures"
DATA_DIR = OUT / "figure_data"
REPORT_DIR = OUT / "reports"
SOURCE_METRICS_ROOT = REPOSITORY_ROOT / "results" / "source_basins"
PACKAGED_FIGURE_DATA = DATA_DIR / "figure_data_weihe_m0_m1_m2_transfer.csv"

MODEL_LABELS = {
    "M0": "M0 static-LUCC",
    "M1": "M1 dynamic-LUCC",
    "M2": "M2 dynamic-LUCC+GDW",
}
MODEL_COLORS = {
    "Observed": "#111111",
    "M0": "#6E6E6E",
    "M1": "#0072B2",
    "M2": "#D55E00",
}
MODEL_ORDER = ["M0", "M1", "M2"]
SOURCE_SLUGS = {
    "M0": "yangtze_m0_static_lucc",
    "M1": "yangtze_m1_dynamic_lucc",
    "M2": "yangtze_m2_dynamic_lucc_gdw",
}
TARGET_SLUGS = {
    "M0": "weihe_m0_static_lucc",
    "M1": "weihe_m1_dynamic_lucc",
    "M2": "weihe_m2_dynamic_lucc_gdw",
}

PERIOD_LABEL = {
    "transfer_eval_1981_2009_after_1yr_warmup": "1981-2009",
    "transfer_1981_1990": "1981-1990",
    "transfer_1991_2000": "1991-2000",
    "transfer_2001_2009": "2001-2009",
}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 8.1,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "legend.fontsize": 6.0,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.01,
        0.98,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 0.35},
        zorder=40,
    )


def read_metrics() -> pd.DataFrame:
    df = pd.read_csv(RUN / "outputs" / "metrics_periods_weihe_m0_m1_m2_transfer.csv")
    df["period_label"] = df["period"].map(PERIOD_LABEL)
    df["panel"] = "target_metrics"
    return df


def read_source_metrics() -> pd.DataFrame:
    rows = []
    for key in MODEL_ORDER:
        path = SOURCE_METRICS_ROOT / SOURCE_SLUGS[key] / "metrics_periods_all_basins.csv"
        if not path.exists():
            path = SOURCE_METRICS_ROOT / SOURCE_SLUGS[key] / "metrics_comparison_ready.csv"
        src = pd.read_csv(path)
        src = src[src["period"].astype(str).str.lower() == "test"].copy()
        src["model_key"] = key
        src["model_name"] = MODEL_LABELS[key]
        src["panel"] = "source_test_metrics"
        rows.append(src)
    return pd.concat(rows, ignore_index=True, sort=False)


def read_hydro() -> pd.DataFrame:
    h = pd.read_csv(RUN / "outputs" / "qsim_qobs_weihe_huaxian_m0_m1_m2_transfer.csv")
    h["Date"] = pd.to_datetime(h["Date"])
    h["panel"] = "daily_hydrograph"
    return h


def read_summary() -> dict:
    with (RUN / "outputs" / "run_summary_weihe_m0_m1_m2_transfer.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def read_process_summary() -> pd.DataFrame:
    terms = [
        ("P", "corr_p_mean_mm_d"),
        ("PET", "pet_mean_mm_d"),
        ("AET", "aet_mean_mm_d"),
        ("quickflow", "quickflow_mean_mm_d"),
        ("interflow", "interflow_mean_mm_d"),
        ("baseflow", "baseflow_mean_mm_d"),
        ("res. capture", "reservoir_capture_mean_mm_d"),
        ("res. release", "reservoir_release_mean_mm_d"),
    ]
    rows = []
    for key in MODEL_ORDER:
        p = pd.read_csv(
            RUN / "outputs" / TARGET_SLUGS[key] / f"water_balance_daily_weihe_{key}.csv"
        )
        p["Date"] = pd.to_datetime(p["Date"])
        d = p[p["Date"].between("1981-01-01", "2009-12-31")]
        for label, col in terms:
            val = float(d[col].mean()) if col in d.columns else 0.0
            rows.append({"panel": "process_summary", "model_key": key, "term": label, "mm_d": val})
    return pd.DataFrame(rows)


def fdc_table(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    columns = {"Qobs_Huaxian_m3s": "Observed", "Qsim_M0_m3s": "M0", "Qsim_M1_m3s": "M1", "Qsim_M2_m3s": "M2"}
    for col, exp in columns.items():
        vals = pd.to_numeric(h[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        vals = np.sort(vals)[::-1]
        exceed = 100.0 * (np.arange(1, len(vals) + 1) / (len(vals) + 1))
        rows.append(pd.DataFrame({"panel": "fdc", "experiment": exp, "exceedance_percent": exceed, "q_m3s": vals}))
    return pd.concat(rows, ignore_index=True)


def monthly_table(h: pd.DataFrame) -> pd.DataFrame:
    d = h[h["Date"].between("1981-01-01", "2009-12-31")].copy()
    d["month"] = d["Date"].dt.month
    rows = []
    columns = {"Qobs_Huaxian_m3s": "Observed", "Qsim_M0_m3s": "M0", "Qsim_M1_m3s": "M1", "Qsim_M2_m3s": "M2"}
    for col, exp in columns.items():
        m = d.groupby("month", as_index=False)[col].mean().rename(columns={col: "q_m3s"})
        m["panel"] = "monthly_climatology"
        m["experiment"] = exp
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def quantile_bias_table(h: pd.DataFrame) -> pd.DataFrame:
    probs = [0.05, 0.50, 0.95]
    labels = ["Q5 high", "Q50 median", "Q95 low"]
    obs = h["Qobs_Huaxian_m3s"].quantile(probs).to_numpy(float)
    rows = []
    for key in MODEL_ORDER:
        sim = h[f"Qsim_{key}_m3s"].quantile(probs).to_numpy(float)
        for label, o, s in zip(labels, obs, sim):
            rows.append(
                {
                    "panel": "quantile_bias",
                    "model_key": key,
                    "quantile": label,
                    "qobs_m3s": o,
                    "qsim_m3s": s,
                    "bias_percent": 100.0 * (s - o) / o if o else np.nan,
                }
            )
    return pd.DataFrame(rows)


def annual_bias_table(h: pd.DataFrame) -> pd.DataFrame:
    d = h[h["Date"].between("1981-01-01", "2009-12-31")].copy()
    d["year"] = d["Date"].dt.year
    rows = []
    for key in MODEL_ORDER:
        ann = d.groupby("year", as_index=False)[["Qobs_Huaxian_m3s", f"Qsim_{key}_m3s"]].mean()
        ann["panel"] = "annual_bias"
        ann["model_key"] = key
        ann["annual_bias_percent"] = 100.0 * (ann[f"Qsim_{key}_m3s"] - ann["Qobs_Huaxian_m3s"]) / ann["Qobs_Huaxian_m3s"]
        rows.append(ann)
    return pd.concat(rows, ignore_index=True, sort=False)


def lucc_summary_table(summary: dict) -> pd.DataFrame:
    path = Path(summary["dynamic_lucc_path"])
    if not path.exists() and PACKAGED_FIGURE_DATA.exists():
        cached = pd.read_csv(PACKAGED_FIGURE_DATA)
        return cached[cached["panel"] == "dynamic_lucc_summary"].dropna(axis=1, how="all").copy()
    lucc = pd.read_csv(path)
    weight_col = "area_shp_km2" if "area_shp_km2" in lucc.columns else "area_valid_km2"
    lucc[weight_col] = pd.to_numeric(lucc[weight_col], errors="coerce")
    lucc["forest_shrub"] = pd.to_numeric(lucc.get("forest", 0.0), errors="coerce").fillna(0.0) + pd.to_numeric(
        lucc.get("shrub", 0.0), errors="coerce"
    ).fillna(0.0)
    classes = {"cropland": "cropland", "grassland": "grassland", "forest+shrub": "forest_shrub", "impervious": "impervious_lu"}
    rows = []
    for year, g in lucc.groupby("year"):
        w = pd.to_numeric(g[weight_col], errors="coerce").to_numpy(float)
        denom = np.nansum(w)
        if denom <= 0:
            continue
        for label, col in classes.items():
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(float)
            rows.append({"panel": "dynamic_lucc_summary", "year": int(year), "class": label, "fraction_percent": 100.0 * np.nansum(vals * w) / denom})
    return pd.DataFrame(rows)


def skill_panel(ax: plt.Axes, metrics: pd.DataFrame, source: pd.DataFrame) -> None:
    d = metrics[metrics["period"] == "transfer_eval_1981_2009_after_1yr_warmup"].set_index("model_key")
    metric_names = ["NSE", "KGE", "Pearson_R"]
    y = np.arange(len(metric_names))
    offsets = {"M0": -0.20, "M1": 0.0, "M2": 0.20}
    for key in MODEL_ORDER:
        s = source[source["model_key"] == key]
        for i, m in enumerate(metric_names):
            if not s.empty and m in s.columns:
                lo, hi = float(s[m].min()), float(s[m].max())
                ax.plot([lo, hi], [i + offsets[key], i + offsets[key]], color=MODEL_COLORS[key], alpha=0.25, linewidth=2.3)
            val = float(d.loc[key, m])
            ax.scatter([val], [i + offsets[key]], color=MODEL_COLORS[key], s=24, zorder=5)
            ax.plot([0, val], [i + offsets[key], i + offsets[key]], color=MODEL_COLORS[key], linewidth=0.8, alpha=0.75)
            ax.text(val + 0.035, i + offsets[key], f"{val:.2f}", va="center", fontsize=5.2)
    ax.axvline(0, color="0.25", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(["NSE", "KGE", "R"])
    ax.set_xlim(-1.55, 1.0)
    ax.set_xlabel("daily metric")
    ax.set_title("Target skill; faint bars show source-basin test range")
    ax.grid(True, axis="x", color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(a)")


def pbias_panel(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    order = list(PERIOD_LABEL.keys())
    y = np.arange(len(order))
    offsets = {"M0": -0.20, "M1": 0.0, "M2": 0.20}
    for key in MODEL_ORDER:
        b = metrics[metrics["model_key"] == key].set_index("period").loc[order]
        vals = b["PBIAS_percent"].to_numpy(float)
        ax.scatter(vals, y + offsets[key], color=MODEL_COLORS[key], s=24, label=MODEL_LABELS[key], zorder=4)
        for yy, val in zip(y + offsets[key], vals):
            ax.plot([0, val], [yy, yy], color=MODEL_COLORS[key], linewidth=0.85, alpha=0.78)
            ax.text(val + 2.2, yy, f"{val:+.0f}%", va="center", fontsize=5.1)
    ax.axvline(0, color="0.25", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([PERIOD_LABEL[p] for p in order])
    ax.invert_yaxis()
    ax.set_xlim(-5, 130)
    ax.set_xlabel("PBIAS (%)")
    ax.set_title("Volume bias by evaluation period")
    ax.grid(True, axis="x", color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(b)")


def hydrograph_panel(ax: plt.Axes, h: pd.DataFrame) -> None:
    d = h[h["Date"].between("1981-01-01", "2009-12-31")]
    series = [("Qobs_Huaxian_m3s", "Observed", 1.05, 0.95), ("Qsim_M0_m3s", "M0", 0.85, 0.70), ("Qsim_M1_m3s", "M1", 0.95, 0.92), ("Qsim_M2_m3s", "M2", 0.85, 0.78)]
    for col, label, lw, alpha in series:
        color = MODEL_COLORS[label] if label == "Observed" else MODEL_COLORS[label]
        legend = "Observed" if label == "Observed" else MODEL_LABELS[label]
        ax.plot(d["Date"], d[col].rolling(30, min_periods=1).mean(), color=color, linewidth=lw, alpha=alpha, label=legend)
    for year in [1991, 2001]:
        ax.axvline(pd.Timestamp(f"{year}-01-01"), color="0.55", linestyle="--", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Q, 30 d rolling\n(m3 s-1)")
    ax.set_title("Daily hydrograph transfer at Huaxian")
    ax.grid(True, which="major", color="#EAEAEA", linewidth=0.55)
    ax.legend(frameon=False, ncol=4, loc="upper left", columnspacing=0.9, handlelength=1.7)
    panel_label(ax, "(c)")


def fdc_panel(ax: plt.Axes, fdc: pd.DataFrame) -> None:
    for exp in ["Observed", *MODEL_ORDER]:
        d = fdc[fdc["experiment"] == exp]
        color = MODEL_COLORS[exp]
        label = "Observed" if exp == "Observed" else exp
        ax.plot(d["exceedance_percent"], d["q_m3s"], color=color, linewidth=1.15 if exp != "Observed" else 1.25, label=label)
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xlabel("exceedance probability (%)")
    ax.set_ylabel("Q (m3 s-1)")
    ax.set_title("Flow-duration behavior")
    ax.grid(True, which="major", color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(d)")


def monthly_panel(ax: plt.Axes, monthly: pd.DataFrame) -> None:
    labels = list("JFMAMJJASOND")
    for exp in ["Observed", *MODEL_ORDER]:
        d = monthly[monthly["experiment"] == exp].sort_values("month")
        ax.plot(d["month"], d["q_m3s"], marker="o", markersize=2.2, linewidth=1.05, color=MODEL_COLORS[exp])
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean Q (m3 s-1)")
    ax.set_title("Monthly climatology")
    ax.grid(True, color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(e)")


def quantile_panel(ax: plt.Axes, qb: pd.DataFrame) -> None:
    order = ["Q5 high", "Q50 median", "Q95 low"]
    x = np.arange(len(order))
    width = 0.24
    for i, key in enumerate(MODEL_ORDER):
        d = qb[qb["model_key"] == key].set_index("quantile").loc[order]
        pos = x + (i - 1) * width
        ax.bar(pos, d["bias_percent"], width=width, color=MODEL_COLORS[key])
        for px, val in zip(pos, d["bias_percent"]):
            ax.text(px, val + (5 if val >= 0 else -7), f"{val:+.0f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=5.0, rotation=90)
    ax.axhline(0, color="0.2", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("bias (%)")
    ax.set_title("FDC quantile bias")
    ax.grid(True, axis="y", color="#EAEAEA", linewidth=0.55)
    ymax = float(qb["bias_percent"].max())
    ymin = min(-100.0, float(qb["bias_percent"].min()) - 25.0)
    ax.set_ylim(ymin, ymax * 1.22)
    panel_label(ax, "(f)")


def process_panel(ax: plt.Axes, proc: pd.DataFrame) -> None:
    terms = ["P", "PET", "AET", "quickflow", "interflow", "baseflow", "res. capture", "res. release"]
    y = np.arange(len(terms))
    offsets = {"M0": -0.20, "M1": 0.0, "M2": 0.20}
    for key in MODEL_ORDER:
        d = proc[proc["model_key"] == key].set_index("term").reindex(terms)
        vals = d["mm_d"].fillna(0.0).to_numpy(float)
        ax.scatter(vals, y + offsets[key], s=22, color=MODEL_COLORS[key], label=key, zorder=3)
        for yy, val in zip(y + offsets[key], vals):
            ax.plot([0, val], [yy, yy], color=MODEL_COLORS[key], linewidth=0.8, alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(terms)
    ax.invert_yaxis()
    ax.set_xlabel("mean flux/state input (mm d-1)")
    ax.set_title("Transferred process diagnostics, 1981-2009")
    ax.grid(True, axis="x", color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(g)")


def lucc_panel(ax: plt.Axes, lucc: pd.DataFrame, summary: dict) -> None:
    colors = {"cropland": "#D55E00", "grassland": "#009E73", "forest+shrub": "#0072B2", "impervious": "#CC79A7"}
    for cls in ["cropland", "grassland", "forest+shrub", "impervious"]:
        d = lucc[lucc["class"] == cls].sort_values("year")
        ax.plot(d["year"], d["fraction_percent"], marker="o", markersize=2.0, linewidth=1.0, color=colors[cls])
        if not d.empty:
            ax.text(float(d["year"].iloc[-1]) + 0.6, float(d["fraction_percent"].iloc[-1]), cls, color=colors[cls], va="center", fontsize=5.2)
    gdw = next((m.get("gdw_regulated_subbasins", 0) for m in summary["models"] if m["model_key"] == "M2"), 0)
    nsub = summary["models"][0]["common_subbasins_used"]
    ax.text(
        0.18,
        0.94,
        f"M2 GDW-regulated subbasins: {gdw}/{nsub}",
        transform=ax.transAxes,
        va="top",
        fontsize=5.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.3},
    )
    ax.set_xlim(float(lucc["year"].min()) - 1, float(lucc["year"].max()) + 7)
    ax.set_xlabel("CLCD year")
    ax.set_ylabel("area fraction (%)")
    ax.set_title("Target LUCC and reservoir constraint")
    ax.grid(True, color="#EAEAEA", linewidth=0.55)
    panel_label(ax, "(h)")


def write_report(metrics: pd.DataFrame, summary: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    eval_rows = metrics[metrics["period"] == "transfer_eval_1981_2009_after_1yr_warmup"].set_index("model_key")
    lines = [
        "# Weihe M0-M1-M2 transfer summary",
        "",
        f"- Target: {summary['target_basin']}, period {summary['eval_period'][0]} to {summary['eval_period'][1]}.",
        f"- M0 uses a documented mean-source basin embedding adaptation because its trained architecture has only three source basin IDs.",
        f"- M1: NSE={eval_rows.loc['M1','NSE']:.3f}, KGE={eval_rows.loc['M1','KGE']:.3f}, R={eval_rows.loc['M1','Pearson_R']:.3f}, PBIAS={eval_rows.loc['M1','PBIAS_percent']:+.1f}%.",
        f"- M0: NSE={eval_rows.loc['M0','NSE']:.3f}, KGE={eval_rows.loc['M0','KGE']:.3f}, R={eval_rows.loc['M0','Pearson_R']:.3f}, PBIAS={eval_rows.loc['M0','PBIAS_percent']:+.1f}%.",
        f"- M2: NSE={eval_rows.loc['M2','NSE']:.3f}, KGE={eval_rows.loc['M2','KGE']:.3f}, R={eval_rows.loc['M2','Pearson_R']:.3f}, PBIAS={eval_rows.loc['M2','PBIAS_percent']:+.1f}%.",
        "- Interpretation: M1 provides the strongest zero-shot Weihe transfer; the GDW-constrained M2 does not improve this arid target transfer without target-domain calibration.",
    ]
    (REPORT_DIR / "summary_weihe_m0_m1_m2_transfer.md").write_text("\n".join(lines), encoding="utf-8")


def make_figure() -> None:
    style()
    metrics = read_metrics()
    source = read_source_metrics()
    hydro = read_hydro()
    summary = read_summary()
    fdc = fdc_table(hydro)
    monthly = monthly_table(hydro)
    qb = quantile_bias_table(hydro)
    annual = annual_bias_table(hydro)
    proc = read_process_summary()
    lucc = lucc_summary_table(summary)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_data = pd.concat([metrics, source, fdc, monthly, qb, annual, proc, lucc], ignore_index=True, sort=False)
    all_data.to_csv(PACKAGED_FIGURE_DATA, index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(7.35, 9.65))
    gs = fig.add_gridspec(
        4,
        3,
        height_ratios=[1.05, 1.55, 1.15, 1.25],
        left=0.085,
        right=0.985,
        top=0.94,
        bottom=0.075,
        wspace=0.46,
        hspace=0.72,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1:])
    ax_c = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, 0])
    ax_e = fig.add_subplot(gs[2, 1])
    ax_f = fig.add_subplot(gs[2, 2])
    ax_g = fig.add_subplot(gs[3, :2])
    ax_h = fig.add_subplot(gs[3, 2])

    skill_panel(ax_a, metrics, source)
    pbias_panel(ax_b, metrics)
    hydrograph_panel(ax_c, hydro)
    fdc_panel(ax_d, fdc)
    monthly_panel(ax_e, monthly)
    quantile_panel(ax_f, qb)
    process_panel(ax_g, proc)
    lucc_panel(ax_h, lucc, summary)

    fig.suptitle("Zero-shot transfer of trained M0-M1-M2 Yangtze models to the arid Weihe basin (Huaxian)", fontsize=9.8, y=0.982)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "figure_weihe_m0_m1_m2_transfer.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "figure_weihe_m0_m1_m2_transfer.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    write_report(metrics, summary)


if __name__ == "__main__":
    make_figure()
