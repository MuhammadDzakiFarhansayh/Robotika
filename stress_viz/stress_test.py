"""Stress test (Person 5): Classical (SMC+DOB) vs DRL (SAC) beyond the design envelope.

Two sweeps, same seeds for every controller (paired comparison):
  A) current speed  : constant current with EXACT magnitude 0 ... 0.6 m/s (design/training range <= 0.3 m/s),
                      drag +-20 %, added mass +-10 % (as in training).
  B) sensor noise   : Gaussian noise on all 13 observations, level k in {0, .005, .01, .02, .04}
                      (sigma_pos = k m, sigma_vel = k/2 m/s, sigma_angvel = k/2 rad/s, sigma_quat = k/4),
                      constant current with exact magnitude 0.2 m/s.
Metrics are computed from the TRUE state (not from the noisy observation).

Usage (from repo root):
    python stress_viz/stress_test.py --quick           # 2 seeds, ~1 min
    python stress_viz/stress_test.py --seeds 20        # full run (~8 min on 2 CPU cores)
    python stress_viz/stress_test.py --plot-only       # re-draw figures from saved CSV
Outputs: stress_results/{sweep_current.csv, sweep_noise.csv, summary_*.csv, fig_*.png}
"""
import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common5 import CONTROLLERS, make_pair, rollout, ROOT

OUT = ROOT / "stress_results"
SPEEDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
NOISE = [0.0, 0.005, 0.01, 0.02, 0.04]
NOISE_CURRENT = 0.2
BASE_ENV = dict(current_mode="constant", drag_uncertainty=0.2, added_mass_uncertainty=0.1, max_steps=400)
METRICS = ["rmse_pos", "ss_pos", "max_tilt_deg", "ss_tilt_deg", "chatter", "thrust", "success", "failed", "t_us"]


def _job(args):
    sweep, name, value, seed = args
    kind, key = CONTROLLERS[name]
    if sweep == "current":
        ctrl, env = make_pair(kind, key, BASE_ENV, current_speed=value, noise=0.0)
    else:
        ctrl, env = make_pair(kind, key, BASE_ENV, current_speed=NOISE_CURRENT, noise=value,
                              noise_seed=10_000 + seed)
    m, _ = rollout(ctrl, env, seed)
    return dict(sweep=sweep, controller=name, value=value, **m)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k not in ("sweep", "controller"):
                r[k] = float(v)
    return rows


def family(name):
    return "SAC (3 seeds pooled)" if name.startswith("SAC") else name


def summarise(rows):
    groups = {}
    for r in rows:
        groups.setdefault((family(r["controller"]), r["value"]), []).append(r)
    out = []
    for (fam, val), rs in sorted(groups.items()):
        row = dict(controller=fam, value=val, n=len(rs))
        for m in METRICS:
            v = np.array([r[m] for r in rs])
            row[m + "_mean"], row[m + "_std"] = float(v.mean()), float(v.std())
        out.append(row)
    return out


# --------------------------------------------------------------------------------- plotting
STYLE = {
    "SMC+DOB (4-DOF)": dict(color="#2B6CB0", marker="o", ls="-"),
    "SMC+DOB (6-DOF)": dict(color="#1A365D", marker="s", ls="-"),
    "SAC (3 seeds pooled)": dict(color="#C53030", marker="^", ls="-"),
}


PANELS_DEFAULT = [("ss_pos", "Steady-state pos. error [cm]", 100, True),
                  ("ss_tilt_deg", "Steady-state tilt [deg]", 1, False),
                  ("thrust", "Mean total thrust [N]", 1, False),
                  ("success", "Success rate [%]", 100, False)]
PANELS_NOISE = [("ss_pos", "Steady-state pos. error [cm]", 100, True),
                ("chatter", "Chattering (mean |dV| per step)", 1, False),
                ("thrust", "Mean total thrust [N]", 1, False),
                ("success", "Success rate [%]", 100, False)]


def plot(summary, xlabel, fname, vline=None, xscale=1.0, panels=PANELS_DEFAULT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6))
    for ax, (m, lab, sc, logy) in zip(axs, panels):
        for fam, st in STYLE.items():
            rs = [r for r in summary if r["controller"] == fam]
            if not rs:
                continue
            x = np.array([r["value"] for r in rs]) * xscale
            y = np.array([r[m + "_mean"] for r in rs]) * sc
            e = np.array([r[m + "_std"] for r in rs]) * sc
            ax.plot(x, y, label=fam, ms=4, lw=1.4, **st)
            if m != "success":
                lo = np.maximum(y - e, 1e-3) if logy else y - e
                ax.fill_between(x, lo, y + e, color=st["color"], alpha=0.12, lw=0)
        if logy:
            ax.set_yscale("log")
        if m == "success":
            ax.set_ylim(-5, 105)
        if vline is not None:
            ax.axvline(vline * xscale, color="gray", ls=":", lw=1)
        ax.set_xlabel(xlabel)
        ax.set_title(lab, fontsize=9)
    axs[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def print_table(summary, label):
    print(f"\n== {label} ==")
    print(f"{'controller':22s} {'value':>6s} {'ss_pos[cm]':>14s} {'tilt[deg]':>12s} {'thrust[N]':>10s} {'chatter':>8s} {'succ':>5s}")
    for r in summary:
        print(f"{r['controller']:22s} {r['value']:6.3f} {r['ss_pos_mean']*100:7.2f}±{r['ss_pos_std']*100:5.2f} "
              f"{r['ss_tilt_deg_mean']:6.1f}±{r['ss_tilt_deg_std']:4.1f} {r['thrust_mean']:10.1f} "
              f"{r['chatter_mean']:8.4f} {r['success_mean']*100:4.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    n = 2 if a.quick else a.seeds

    if not a.plot_only:
        jobs = [("current", c, v, s) for c in CONTROLLERS for v in SPEEDS for s in range(n)]
        jobs += [("noise", c, v, s) for c in CONTROLLERS for v in NOISE for s in range(n)]
        print(f"{len(jobs)} episodes on {a.workers} worker(s)...")
        with Pool(a.workers) as pool:
            rows = pool.map(_job, jobs, chunksize=4)
        _write(OUT / "sweep_current.csv", [r for r in rows if r["sweep"] == "current"])
        _write(OUT / "sweep_noise.csv", [r for r in rows if r["sweep"] == "noise"])

    sc = summarise(_read(OUT / "sweep_current.csv"))
    sn = summarise(_read(OUT / "sweep_noise.csv"))
    _write(OUT / "summary_current.csv", sc)
    _write(OUT / "summary_noise.csv", sn)
    print_table(sc, "Sweep A: current speed [m/s]")
    print_table(sn, f"Sweep B: sensor-noise level (current {NOISE_CURRENT} m/s)")
    plot(sc, "Current speed [m/s]", "fig_stress_current.png", vline=0.3)
    plot(sn, "Position noise $\\sigma_p$ [cm]", "fig_stress_noise.png", xscale=100, panels=PANELS_NOISE)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
