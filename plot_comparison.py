"""Generate publication-ready comparison plots: Classical (SMC+DOB) vs DRL (SAC).

Place this script in Robotika/ (next to eval_results/) and run:
    python plot_comparison.py
    python plot_comparison.py --results-dir eval_results --out-dir eval_results/figures
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCENARIOS = ["S1_none", "S2_constant", "S3_timevar", "S4_stress"]
SCEN_LABELS = ["S1\nNo Current", "S2\nConstant", "S3\nTime-Var", "S4\nStress Test"]

MAIN_CTRLS = ["smc_dob", "smc_dob_6dof", "sac_none_ALL", "sac_const_ALL"]
CTRL_LABELS = {
    "smc_dob": "SMC+DOB (4-DOF)",
    "smc_dob_6dof": "SMC+DOB (6-DOF)",
    "sac_none_ALL": "SAC Stage 1 (none)",
    "sac_const_ALL": "SAC Stage 2 (const)",
}
CTRL_COLORS = {
    "smc_dob": "#2B6CB0",       # Steel Blue
    "smc_dob_6dof": "#1A365D",  # Deep Navy
    "sac_none_ALL": "#DD6B20",  # Warm Amber
    "sac_const_ALL": "#C53030", # Crimson Red
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _get_vals(df_sum, ctrls, col, scale=1.0):
    means = np.zeros((len(ctrls), len(SCENARIOS)))
    stds = np.zeros((len(ctrls), len(SCENARIOS)))
    for i, c in enumerate(ctrls):
        for j, s in enumerate(SCENARIOS):
            row = df_sum[(df_sum["controller"] == c) & (df_sum["scenario"] == s)]
            if not row.empty:
                means[i, j] = float(row[f"{col}_mean"].iloc[0]) * scale
                stds[i, j] = float(row[f"{col}_std"].iloc[0]) * scale
    return means, stds


def plot_success_and_ss_error(df_sum, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(SCENARIOS))
    w = 0.19

    # Panel A: Success Rate
    ax = axes[0]
    succ_m, _ = _get_vals(df_sum, MAIN_CTRLS, "success", scale=100.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        bars = ax.bar(
            x + offset, succ_m[i], width=w,
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#2D3748"
            )
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) Station-Keeping Success Rate")
    ax.set_axisbelow(True)

    # Panel B: Steady-State Position Error (log scale, cm)
    ax = axes[1]
    ss_m, _ = _get_vals(df_sum, MAIN_CTRLS, "ss_pos", scale=100.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        bars = ax.bar(
            x + offset, np.maximum(ss_m[i], 1e-4), width=w,
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
        for b, val in zip(bars, ss_m[i]):
            lbl = f"{val:.3f}" if val < 0.05 else (f"{val:.2f}" if val < 1.0 else f"{val:.1f}")
            ax.text(
                b.get_x() + b.get_width() / 2, max(val, 1e-4) * 1.18, lbl,
                ha="center", va="bottom", fontsize=7.0, rotation=90, color="#2D3748"
            )
    ax.axhline(20.0, color="#718096", linestyle=":", linewidth=1.2, label="Tolerance (20 cm)")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 120)
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylabel("Steady-State Position Error (cm, log scale)")
    ax.set_title("(b) Steady-State Position Accuracy")
    ax.set_axisbelow(True)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, fontsize=9)
    plt.tight_layout()
    out_path = out_dir / "fig1_success_and_ss_error.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_effort_and_chattering(df_sum, df_ep, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(SCENARIOS))
    w = 0.19

    # Panel A: Mean Thruster Force (bar + std error bars)
    ax = axes[0]
    th_m, th_s = _get_vals(df_sum, MAIN_CTRLS, "thrust", scale=1.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        ax.bar(
            x + offset, th_m[i], width=w, yerr=th_s[i], capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#4A5568"},
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylabel("Mean Total Thrust Force (N)")
    ax.set_title("(a) Control Effort (Mean ± Std)")
    ax.set_ylim(0, 110)
    ax.set_axisbelow(True)

    # Panel B: Control Chattering (log scale)
    ax = axes[1]
    ch_m, _ = _get_vals(df_sum, MAIN_CTRLS, "chatter", scale=1.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        bars = ax.bar(
            x + offset, np.maximum(ch_m[i], 1e-5), width=w,
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
        for b, val in zip(bars, ch_m[i]):
            lbl = f"{val:.4f}" if val < 0.01 else f"{val:.2f}"
            ax.text(
                b.get_x() + b.get_width() / 2, val * 1.18, lbl,
                ha="center", va="bottom", fontsize=7.0, rotation=90, color="#2D3748"
            )
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylabel("Chattering: Mean |Δu| per Step (log scale)")
    ax.set_title("(b) Thruster Command Chattering")
    ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=9)
    plt.tight_layout()
    out_path = out_dir / "fig2_effort_and_chattering.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_transient_and_tilt(df_sum, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(SCENARIOS))
    w = 0.19

    # Panel A: Position RMSE (m)
    ax = axes[0]
    rm_m, rm_s = _get_vals(df_sum, MAIN_CTRLS, "rmse_pos", scale=1.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        ax.bar(
            x + offset, rm_m[i], width=w, yerr=rm_s[i], capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#4A5568"},
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylabel("Position RMSE (m)")
    ax.set_title("(a) Overall Position RMSE (Transient + Steady-State)")
    ax.set_ylim(0, 0.45)
    ax.set_axisbelow(True)

    # Panel B: Roll/Pitch Tilt (deg)
    ax = axes[1]
    ti_m, _ = _get_vals(df_sum, MAIN_CTRLS, "ss_tilt_deg", scale=1.0)
    for i, c in enumerate(MAIN_CTRLS):
        offset = (i - 1.5) * w
        ax.bar(
            x + offset, ti_m[i], width=w,
            label=CTRL_LABELS[c], color=CTRL_COLORS[c], edgecolor="white", linewidth=0.6
        )
        for j, val in enumerate(ti_m[i]):
            if val >= 0.5:
                ax.text(
                    x[j] + offset, val + 0.4, f"{val:.1f}°",
                    ha="center", va="bottom", fontsize=7.2, rotation=90, color="#2D3748"
                )
    ax.axhline(np.degrees(0.2), color="#718096", linestyle=":", linewidth=1.2, label="Attitude Limit (11.5°)")
    ax.set_xticks(x)
    ax.set_xticklabels(SCEN_LABELS)
    ax.set_ylabel("Steady-State Roll/Pitch Tilt (°)")
    ax.set_title("(b) Passive 4-DOF Tilt vs Active 6-DOF Control")
    ax.set_ylim(0, 23)
    ax.set_axisbelow(True)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, fontsize=9)
    plt.tight_layout()
    out_path = out_dir / "fig3_rmse_and_tilt.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_sac_seed_variance(df_sum, df_ep, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    seed_ctrls = ["smc_dob", "sac_s0_const", "sac_s1_const", "sac_s2_const"]
    seed_labels = ["SMC+DOB\n(4-DOF)", "SAC\nSeed 0", "SAC\nSeed 1", "SAC\nSeed 2"]
    seed_colors = ["#2B6CB0", "#E53E3E", "#DD6B20", "#805AD5"]

    # Panel A: Boxplot of Steady-State Error on S4_stress
    ax = axes[0]
    s4 = df_ep[df_ep["scenario"] == "S4_stress"]
    data_box = [s4[s4["controller"] == c]["ss_pos"].values * 100.0 for c in seed_ctrls]
    bp = ax.boxplot(
        data_box, patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.6},
        whiskerprops={"color": "#4A5568"},
        capprops={"color": "#4A5568"},
        flierprops={"marker": "o", "markersize": 4, "alpha": 0.6},
    )
    ax.set_xticklabels(seed_labels)
    for patch, col in zip(bp["boxes"], seed_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    ax.axhline(20.0, color="#718096", linestyle=":", linewidth=1.2, label="Tolerance (20 cm)")
    ax.set_ylabel("Steady-State Position Error (cm)")
    ax.set_title("(a) S4 Stress Test: Steady-State Error Distribution")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_axisbelow(True)

    # Panel B: Success Rate across S2, S3, S4 per DRL seed vs SMC+DOB
    ax = axes[1]
    scens_sub = ["S2_constant", "S3_timevar", "S4_stress"]
    scens_lbl = ["S2 Constant", "S3 Time-Var", "S4 Stress"]
    x = np.arange(len(scens_sub))
    w = 0.19
    for i, (c, lbl, col) in enumerate(zip(seed_ctrls, seed_labels, seed_colors)):
        vals = []
        for s in scens_sub:
            row = df_sum[(df_sum["controller"] == c) & (df_sum["scenario"] == s)]
            vals.append(float(row["success_mean"].iloc[0]) * 100.0 if not row.empty else 0.0)
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, label=lbl.replace("\n", " "), color=col, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#2D3748"
            )
    ax.set_xticks(x)
    ax.set_xticklabels(scens_lbl)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(b) DRL Seed-to-Seed Variance vs SMC+DOB (4-DOF)")
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out_path = out_dir / "fig4_drl_seed_variance.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("eval_results"))
    ap.add_argument("--out-dir", type=Path, default=Path("eval_results/figures"))
    args = ap.parse_args()

    sum_path = args.results_dir / "summary.csv"
    ep_path = args.results_dir / "episodes.csv"
    if not sum_path.exists():
        sum_path = Path("summary.csv")
        ep_path = Path("episodes.csv")

    df_sum = pd.read_csv(sum_path)
    df_ep = pd.read_csv(ep_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_success_and_ss_error(df_sum, args.out_dir),
        plot_effort_and_chattering(df_sum, df_ep, args.out_dir),
        plot_transient_and_tilt(df_sum, args.out_dir),
        plot_sac_seed_variance(df_sum, df_ep, args.out_dir),
    ]
    print("Generated figures:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
