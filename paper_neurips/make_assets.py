#!/usr/bin/env python
"""Writes the summary tables (results/tables/*.csv) and the figures used by the draft.

The tables are the aggregated results of the runs described in the paper
(October-November 2026 sessions). The per-run CSVs lived in the cloud
container and were lost when it was recycled; the aggregates below were
transcribed from the run logs and reports and are the paper's source of truth.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGS = Path(__file__).resolve().parent / "figures"
SURFACE, INK, INK2, MUTED, GRID, BASELINE = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


# ----------------------------------------------------------------------------- #
# 1. Learning curve (checkpoint protocol: polygon bootstrap, grouped CV, 5 seeds)
# ----------------------------------------------------------------------------- #
LEARNING_CURVE = pd.DataFrame({
    "n_kenya": [394, 788, 1182, 1576, 1970, 2364, 2758, 3152, 3546, 3940] * 2,
    "model": ["logreg"] * 10 + ["rf"] * 10,
    "kenya_auc": [0.619, 0.661, 0.629, 0.621, 0.639, 0.630, 0.636, 0.644, 0.623, 0.626,
                  0.525, 0.575, 0.558, 0.550, 0.581, 0.558, 0.565, 0.539, 0.539, 0.527],
    "kenya_sd": [0.079, 0.089, 0.116, 0.103, 0.061, 0.027, 0.029, 0.020, 0.020, 0.000,
                 0.091, 0.090, 0.056, 0.060, 0.046, 0.050, 0.048, 0.027, 0.034, 0.024],
    "global_auc": [0.689, 0.705, 0.709, 0.709, 0.712, 0.710, 0.711, 0.712, 0.712, 0.711,
                   0.700, 0.705, 0.694, 0.685, 0.712, 0.686, 0.691, 0.694, 0.690, 0.683],
    "global_sd": [0.005, 0.003, 0.003, 0.004, 0.003, 0.002, 0.002, 0.001, 0.001, 0.000,
                  0.015, 0.026, 0.009, 0.015, 0.014, 0.010, 0.005, 0.008, 0.006, 0.015],
    "gain": [0.069, 0.044, 0.080, 0.089, 0.074, 0.080, 0.075, 0.067, 0.089, 0.085,
             0.175, 0.131, 0.136, 0.135, 0.131, 0.129, 0.126, 0.155, 0.152, 0.156],
    "gain_lo": [-0.243, -0.230, -0.219, -0.276, -0.293, -0.270, -0.291, -0.300, -0.291, -0.283,
                -0.001, 0.010, 0.004, -0.019, -0.004, -0.023, -0.013, -0.017, -0.020, -0.024],
    "gain_hi": [0.286, 0.231, 0.270, 0.310, 0.302, 0.299, 0.306, 0.286, 0.316, 0.303,
                0.348, 0.273, 0.271, 0.287, 0.265, 0.286, 0.264, 0.326, 0.342, 0.343],
})

# ----------------------------------------------------------------------------- #
# 2. Fine-tuning budget sweep (Kenya test AUC, 100% local data, mean over 3 seeds)
# ----------------------------------------------------------------------------- #
SWEEP = pd.DataFrame({
    "epochs": [0, 1, 3, 5, 15, 40] * 1 + [1, 3, 5, 15, 40] * 3,
    "variant": ["crop_full_ft"] * 6 + ["crop_frozen"] * 5 + ["random"] * 5 + ["maize_full_ft"] * 5,
    "auc": [0.774, 0.754, 0.735, 0.726, 0.673, 0.617,
            0.737, 0.765, 0.780, 0.802, 0.790,
            0.695, 0.704, 0.706, 0.675, 0.668,
            0.744, 0.760, 0.759, 0.719, 0.660],
    "sd": [0.0, 0.002, 0.007, 0.010, 0.014, 0.022,
           0.003, 0.002, 0.005, 0.001, 0.008,
           0.049, 0.025, 0.031, 0.024, 0.074,
           0.005, 0.014, 0.020, 0.008, 0.009],
})

# ----------------------------------------------------------------------------- #
# 3. Leave-one-country-out, crop vs non-crop: gain of best transfer over scratch (all local data)
# ----------------------------------------------------------------------------- #
LOCO = pd.DataFrame([
    ("Brazil", 0.181, 0.989, 0.194, 346, 0.591, 0.820), ("Burkina Faso", 0.122, 0.969, 0.303, 48, 0.587, 0.744),
    ("Canada", 0.092, 0.990, 0.090, 247, 0.825, 0.899), ("DR Congo", 0.053, 0.944, 0.036, 158, 0.625, 0.605),
    ("Ethiopia", 0.059, 0.955, 0.158, 154, 0.798, 0.878), ("France", 0.046, 0.984, 0.085, 2478, 0.759, 0.742),
    ("Germany", 0.036, 0.980, 0.166, 76, 0.857, 0.881), ("India", 0.064, 0.946, 0.086, 285, 0.806, 0.831),
    ("Kazakhstan", 0.028, 0.921, 0.102, 178, 0.736, 0.747), ("Kenya", 0.086, 0.965, 0.156, 73, 0.707, 0.723),
    ("Madagascar", 0.054, 0.984, 0.199, 66, 0.686, 0.544), ("Mali", 0.058, 0.985, 0.410, 96, 0.740, 0.786),
    ("China", 0.048, 0.936, 0.043, 290, 0.804, 0.829), ("Russia", 0.033, 0.960, 0.116, 362, 0.777, 0.757),
    ("Rwanda", 0.032, 0.905, 0.142, 20, 0.681, 0.703), ("Senegal", 0.084, 0.979, 0.041, 24, 0.602, 0.656),
    ("South Africa", 0.056, 0.980, 0.131, 159, 0.703, 0.726), ("Sudan", 0.022, 0.858, 0.112, 158, 0.896, 0.871),
    ("Tanzania", 0.027, 0.940, 0.190, 106, 0.830, 0.760), ("Togo", 0.026, 0.946, 0.162, 33, 0.868, 0.804),
    ("Uganda", 0.011, 0.935, 0.209, 40, 0.891, 0.788), ("USA", 0.046, 0.935, 0.102, 354, 0.736, 0.710),
], columns=["country", "gain", "domain_auc", "prior_shift", "nearest_km", "scratch", "zero_shot"])

LOCO_CURVE = pd.DataFrame({
    "method": ["scratch", "xgb_local", "lp", "ft3", "lpft", "ft15"],
    "n64": [0.658, 0.653, 0.770, 0.772, 0.771, 0.770], "n256": [0.703, 0.713, 0.775, 0.787, 0.775, 0.776],
    "n1024": [0.708, 0.721, 0.755, 0.769, 0.758, 0.759], "all": [0.750, 0.757, 0.785, 0.796, 0.788, 0.789],
})
# Course baseline for the same protocol, re-run on release 14 by scripts/loco_course_baseline.py
# (fresh block draws and subsamples, so comparable in distribution but not paired with the rows above):
# mean over seeds within a country, then over the 22 countries.
LOCO_COURSE_CSV = TABLES / "loco_course_baseline.csv"
if LOCO_COURSE_CSV.exists():
    _course = pd.read_csv(LOCO_COURSE_CSV)
    _course["size"] = _course["size"].astype(str)
    _course_mean = _course.groupby(["country", "size"])[["auc_local", "auc_pooled"]].mean().groupby("size").mean()
    for _method, _col in (("logreg_local", "auc_local"), ("logreg_pooled", "auc_pooled")):
        LOCO_CURVE.loc[len(LOCO_CURVE)] = [_method] + [round(float(_course_mean.loc[s, _col]), 3) for s in ("64", "256", "1024", "all")]

# ----------------------------------------------------------------------------- #
# 4. Kenya transfer study (LSTM; spatial-CV selection; 5 seeds; pixel-bootstrap CIs)
# ----------------------------------------------------------------------------- #
KENYA_TRANSFER = pd.DataFrame([
    ("raw", "none", "logreg_local", 0.682, np.nan, 0.646, 0.718), ("raw", "none", "xgb_local", 0.556, 0.017, 0.519, 0.592),
    ("lstm", "none", "scratch", 0.713, 0.032, 0.677, 0.750), ("raw", "none", "logreg_global", 0.688, np.nan, 0.649, 0.728),
    ("raw", "none", "xgb_global", 0.675, 0.012, 0.639, 0.712), ("lstm", "none", "joint", 0.659, 0.029, 0.624, 0.693),
    ("lstm", "crop", "zero_shot", 0.728, np.nan, 0.693, 0.765), ("lstm", "crop", "ft", 0.713, 0.003, 0.672, 0.750),
    ("lstm", "crop", "l2sp", 0.704, 0.013, 0.662, 0.742), ("lstm", "crop", "lpft", 0.728, 0.003, 0.688, 0.763),
    ("lstm", "crop", "lp", 0.744, 0.004, 0.713, 0.779), ("lstm", "crop", "probe_logreg", 0.662, 0.000, 0.620, 0.700),
    ("lstm", "crop", "probe_xgb", 0.730, 0.000, 0.700, 0.765),
    ("lstm", "multiclass", "zero_shot", 0.686, np.nan, 0.645, 0.724), ("lstm", "multiclass", "ft", 0.812, 0.012, 0.780, 0.844),
    ("lstm", "multiclass", "lp", 0.766, 0.006, 0.734, 0.801), ("lstm", "multiclass", "lpft", 0.780, 0.004, 0.749, 0.815),
    ("lstm", "ssl", "ft", 0.775, 0.017, 0.741, 0.811), ("lstm", "ssl", "lp", 0.717, 0.029, 0.681, 0.756),
    ("lstm", "ssl", "lpft", 0.751, 0.010, 0.717, 0.785),
    ("cnn", "none", "scratch", 0.674, np.nan, np.nan, np.nan), ("cnn", "crop", "zero_shot", 0.703, np.nan, np.nan, np.nan),
    ("cnn", "crop", "lp", 0.758, np.nan, np.nan, np.nan), ("cnn", "crop", "ft", 0.745, np.nan, np.nan, np.nan),
    ("cnn", "crop", "lpft", 0.755, np.nan, np.nan, np.nan),
], columns=["backbone", "regime", "method", "auc", "seed_sd", "ci_lo", "ci_hi"])

PRETRAIN_SEEDS = pd.DataFrame([
    ("crop", "zero_shot", 0.734, 0.013, 0.726, 0.754), ("crop", "lp", 0.758, 0.019, 0.742, 0.783),
    ("crop", "ft", 0.716, 0.005, 0.710, 0.723), ("crop", "lpft", 0.762, 0.027, 0.744, 0.802),
    ("multiclass", "zero_shot", 0.732, 0.040, 0.686, 0.781), ("multiclass", "lp", 0.802, 0.030, 0.767, 0.834),
    ("multiclass", "ft", 0.797, 0.016, 0.780, 0.812), ("multiclass", "lpft", 0.812, 0.029, 0.775, 0.843),
], columns=["regime", "method", "mean", "sd", "min", "max"])

BASELINES = pd.DataFrame([
    ("logreg", "kenya", "C=1.0", 0.940, 0.037, 0.567, 0.626, 0.478, 0.735, 0.718, 0.529, 0.839, 0.719, 73),
    ("logreg", "kenya+global", "C=0.01", 0.838, 0.065, 0.514, 0.711, 0.417, 0.873, 0.752, 0.605, 0.856, 0.761, 60),
    ("rf", "kenya", "min_samples_leaf=5", 0.969, 0.021, 0.131, 0.568, 0.358, 0.759, 0.571, 0.304, 0.759, 0.579, 50),
    ("rf", "kenya+global", "min_samples_leaf=1", 0.967, 0.016, 0.080, 0.697, 0.410, 0.868, 0.615, 0.364, 0.789, 0.348, 49),
], columns=["model", "condition", "selected", "cv_auc", "cv_sd", "threshold", "test_auc", "auc_lo", "auc_hi", "f1_thr", "f1_lo", "f1_hi", "f1_half", "pct_pred_maize"])


def fig_learning_curve():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), facecolor=SURFACE)
    for ax, model, label in zip(axes[:2], ("logreg", "rf"), ("Logistic regression", "Random forest")):
        style(ax)
        d = LEARNING_CURVE[LEARNING_CURVE.model == model]
        ax.errorbar(d.n_kenya, d.kenya_auc, yerr=d.kenya_sd, color=BLUE, lw=1.8, marker="o", ms=4, capsize=2.5, label="Kenya only")
        ax.errorbar(d.n_kenya, d.global_auc, yerr=d.global_sd, color=ORANGE, lw=1.8, marker="o", ms=4, capsize=2.5, label="Kenya + global")
        ax.axhline(0.5, color=BASELINE, lw=1, ls=":")
        ax.set_xlabel("Kenyan training points")
        ax.set_ylabel("test ROC AUC")
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_ylim(0.42, 0.78)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    ax = axes[2]
    style(ax)
    for model, color, label in (("logreg", BLUE, "Logistic regression"), ("rf", ORANGE, "Random forest")):
        d = LEARNING_CURVE[LEARNING_CURVE.model == model]
        ax.fill_between(d.n_kenya, d.gain_lo, d.gain_hi, color=color, alpha=0.13, lw=0)
        ax.plot(d.n_kenya, d.gain, color=color, lw=1.8, marker="o", ms=4, label=label)
    ax.axhline(0, color=BASELINE, lw=1, ls=":")
    ax.set_xlabel("Kenyan training points")
    ax.set_ylabel("gain from global data (ΔAUC)")
    ax.set_title("Paired polygon bootstrap, 95% band", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "learning_curve.pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_sweep():
    fig, ax = plt.subplots(figsize=(5.6, 3.3), facecolor=SURFACE)
    style(ax)
    x = {0: 0, 1: 1, 3: 2, 5: 3, 15: 4, 40: 5}
    for variant, color, ls, label in (("crop_full_ft", ORANGE, "-", "Crop-pretrained, all weights trained (lr 1e-4)"),
                                      ("crop_frozen", MAGENTA, "--", "Crop-pretrained, body frozen, head trained (lr 1e-3)"),
                                      ("random", BLUE, "-", "Random init, all weights trained (lr 1e-3)"),
                                      ("maize_full_ft", AQUA, ":", "Maize-pretrained, all weights trained (lr 1e-4)")):
        d = SWEEP[SWEEP.variant == variant]
        ax.errorbar([x[e] for e in d.epochs], d.auc, yerr=d.sd, color=color, ls=ls, marker="o", ms=4, lw=1.7, capsize=2, label=label)
    ax.set_xticks(list(x.values()), [str(e) for e in x])
    ax.set_xlabel("fine-tuning epochs on the Kenyan training set (0 = zero-shot)")
    ax.set_ylabel("test ROC AUC")
    ax.legend(frameon=False, fontsize=7, loc="lower left", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(FIGS / "finetune_sweep.pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_loco():
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), facecolor=SURFACE)
    ax = axes[0]
    style(ax)
    ax.scatter(LOCO.domain_auc, LOCO.gain, s=22, color=BLUE, linewidths=0)
    for _, r in LOCO.iterrows():
        ax.annotate(r.country, (r.domain_auc, r.gain), xytext=(3, 2), textcoords="offset points", fontsize=7, color=INK2)
    rho, p = spearmanr(LOCO.domain_auc, LOCO.gain)
    ax.axhline(0, color=BASELINE, lw=1, ls=":")
    ax.set_xlabel("domain-classifier AUC between local training points and test region")
    ax.set_ylabel("best transfer method − scratch (ΔAUC)")
    ax.set_title(f"Gain vs. shift, 22 countries (Spearman ρ = {rho:.2f}, p = {p:.1g})", fontsize=9.5, loc="left")
    ax = axes[1]
    style(ax)
    xs = np.arange(4)
    for method, color, ls, label in (("logreg_local", AQUA, "-", "Logistic regression, local (course baseline)"),
                                     ("logreg_pooled", AQUA, "--", "Logistic regression, local + global points"),
                                     ("scratch", BLUE, "-", "LSTM from scratch"), ("xgb_local", MUTED, "-", "XGBoost (raw)"),
                                     ("lp", MAGENTA, "-", "Linear probe"), ("ft3", YELLOW, "-", "Fine-tune 3 ep."),
                                     ("ft15", "#6250d6", "-", "Fine-tune 15 ep.")):
        rows = LOCO_CURVE[LOCO_CURVE.method == method]
        if rows.empty:
            continue
        d = rows.iloc[0]
        ax.plot(xs, [d.n64, d.n256, d.n1024, d["all"]], color=color, ls=ls, marker="o", ms=4, lw=1.7, label=label)
    ax.axhline(0.764, color=ORANGE, ls=":", lw=1.4, label="Zero-shot (no local labels)")
    ax.set_xticks(xs, ["64", "256", "1,024", "all"])
    ax.set_xlabel("local labelled points")
    ax.set_ylabel("test-region AUC, mean over countries")
    ax.set_title("Learning curves, mean over 22 countries", fontsize=9.5, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               labelcolor=INK2, columnspacing=1.5, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(FIGS / "loco.pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return rho, p


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(exist_ok=True)
    LEARNING_CURVE.to_csv(TABLES / "learning_curve_checkpoint.csv", index=False)
    SWEEP.to_csv(TABLES / "finetune_sweep_kenya.csv", index=False)
    LOCO.to_csv(TABLES / "loco_gain_vs_shift.csv", index=False)
    LOCO_CURVE.to_csv(TABLES / "loco_mean_curves.csv", index=False)
    KENYA_TRANSFER.to_csv(TABLES / "kenya_transfer_study.csv", index=False)
    PRETRAIN_SEEDS.to_csv(TABLES / "kenya_pretrain_seeds.csv", index=False)
    BASELINES.to_csv(TABLES / "checkpoint_baselines.csv", index=False)
    fig_learning_curve()
    fig_sweep()
    rho, p = fig_loco()
    print(f"wrote tables to {TABLES} and figures to {FIGS}; LOCO Spearman rho={rho:.2f} p={p:.2g}")
