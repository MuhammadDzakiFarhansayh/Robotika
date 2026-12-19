"""Head-to-head evaluation: Classical (SMC+DOB) vs DRL (SAC) on S1-S4.

Place this file in the repo root (Robotika/evaluate.py), next to auv-sim/, classical/, and drl/.

Usage:
    python evaluate.py --quick          # fast 2-seed sanity check
    python evaluate.py --seeds 20       # full benchmark -> eval_results/
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import io
import zipfile
import torch

_orig_torch_load = torch.load

def _safe_torch_load(f, *args, **kwargs):
    if isinstance(f, zipfile.ZipExtFile):
        f = io.BytesIO(f.read())
    return _orig_torch_load(f, *args, **kwargs)

torch.load = _safe_torch_load

# ------------------------------------------------------------------ path setup
ROOT = Path(__file__).resolve().parent
for cand in (
    ROOT / "auv-sim" / "auv-sim",
    ROOT / "auv-sim",
    ROOT / "classical",
    ROOT / "drl",
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from auv_sim.quat import quat_to_euler
from smc import SMCController
from common import SACController

OUT_DIR = ROOT / "eval_results"

# Identical test scenarios to classical/run_smc.py
SCENARIOS = {
    "S1_none": dict(current_mode="none"),
    "S2_constant": dict(current_mode="constant", current_speed_max=0.3),
    "S3_timevar": dict(current_mode="time_varying", current_speed_max=0.3),
    "S4_stress": dict(
        current_mode="time_varying",
        current_speed_max=0.45,
        drag_uncertainty=0.4,
        added_mass_uncertainty=0.2,
    ),
}

METRICS = [
    "rmse_pos",
    "ss_pos",
    "ss_yaw_deg",
    "ss_tilt_deg",
    "settle_s",
    "chatter",
    "thrust",
    "sat_frac",
    "success",
    "failed",
    "t_us",
]


def settling_time(t: np.ndarray, e: np.ndarray, tol: float = 0.2) -> float:
    """First time after which position error stays < tol (inf if never)."""
    out = np.where(e >= tol)[0]
    if len(out) == 0:
        return 0.0
    if out[-1] == len(e) - 1:
        return float("inf")
    return float(t[out[-1] + 1])


def run_episode(ctrl, env_kwargs: dict, seed: int) -> dict:
    """Run one episode for either SMCController or SACController."""
    env = ctrl.make_env(env_kwargs)
    obs, _ = env.reset(seed=seed)

    t_list, e_pos_list, e_ang_list = [], [], []
    yaw_list, rp_list, thr_cmd_list = [], [], []
    f_list, sat_list, act_times = [], [], []
    terminated = False

    while True:
        t0 = time.perf_counter()
        action = ctrl.act(obs)
        act_times.append(time.perf_counter() - t0)

        obs, _, term, trunc, info = env.step(action)

        # Normalize chattering metric to 8-thruster command [-1, 1]^8 for both controllers
        if len(action) == 8:
            thr_cmd = np.asarray(action, dtype=float)
        else:
            thr_cmd, _ = env.unwrapped.thr.allocate(info["tau_cmd"])

        rp = np.degrees(quat_to_euler(obs[3:7]))
        t_list.append(info["t"])
        e_pos_list.append(info["e_pos_norm"])
        e_ang_list.append(info["e_ang"])
        yaw_list.append(rp[2])
        rp_list.append(rp[:2])
        thr_cmd_list.append(thr_cmd)
        f_list.append(info["thruster_force"])
        sat_list.append(info["alloc_saturated"])

        if term or trunc:
            terminated = bool(term)
            break

    t_arr = np.asarray(t_list)
    e_pos = np.asarray(e_pos_list)
    e_ang = np.asarray(e_ang_list)
    yaw = np.asarray(yaw_list)
    rp = np.asarray(rp_list)
    thr_cmd = np.asarray(thr_cmd_list)
    f = np.asarray(f_list)
    sat = np.asarray(sat_list)

    tail = slice(int(0.75 * len(t_arr)), len(t_arr))  # last 5 s of 20 s episode

    return dict(
        seed=seed,
        failed=int(terminated),
        rmse_pos=float(np.sqrt(np.mean(e_pos ** 2))),
        ss_pos=float(np.mean(e_pos[tail])),
        ss_yaw_deg=float(np.mean(np.abs(yaw[tail]))),
        ss_tilt_deg=float(np.mean(np.linalg.norm(rp[tail], axis=1))),
        settle_s=settling_time(t_arr, e_pos, tol=0.2),
        chatter=float(np.mean(np.abs(np.diff(thr_cmd, axis=0)))),
        thrust=float(np.mean(np.sum(np.abs(f), axis=1))),
        sat_frac=float(np.mean(sat)),
        success=int(e_pos[-1] < 0.2 and e_ang[-1] < 0.2),
        t_us=float(np.mean(act_times) * 1e6),
    )


def build_controllers(drl_runs_dir: Path, include_all_smc: bool = False):
    controllers = {}

    smc_variants = (
        ["smc_sign", "smc_bl", "smc_dob", "smc_dob_6dof"]
        if include_all_smc
        else ["smc_dob", "smc_dob_6dof"]
    )
    for v in smc_variants:
        controllers[v] = ("classical", lambda p=v: SMCController(p))

    for stage in ("none", "const"):
        for s in ("s0", "s1", "s2"):
            seed_name = f"{s}_{stage}"
            run_path = drl_runs_dir / seed_name
            if (run_path / "config.json").exists():
                sac_ctrl = SACController(run_path)
                controllers[f"sac_{seed_name}"] = (f"drl_{stage}", lambda c=sac_ctrl: c)
            else:
                print(f"[WARN] Skipping {run_path} (not found)")

    return controllers

def summarise(rows, group_key="controller"):
    groups = {}
    for r in rows:
        groups.setdefault((r[group_key], r["scenario"]), []).append(r)

    summary = []
    for (ctrl_name, scen), rs in groups.items():
        row = {"controller": ctrl_name, "scenario": scen, "n": len(rs)}
        for m in METRICS:
            v = np.array([r[m] for r in rs], dtype=float)
            fin = v[np.isfinite(v)]
            row[f"{m}_mean"] = float(np.mean(fin)) if len(fin) else float("inf")
            row[f"{m}_std"] = float(np.std(fin)) if len(fin) else 0.0
        summary.append(row)
    return summary


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_table(summary_rows):
    header = (
        f"{'controller':16s} {'scenario':12s} {'n':>3s} "
        f"{'RMSE[m]':>13s} {'ss_pos[cm]':>13s} {'tilt[deg]':>10s} "
        f"{'chatter':>9s} {'thrust[N]':>10s} {'succ':>6s} {'t[us]':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in summary_rows:
        print(
            f"{r['controller']:16s} {r['scenario']:12s} {r['n']:3d} "
            f"{r['rmse_pos_mean']:5.3f}±{r['rmse_pos_std']:5.3f}  "
            f"{r['ss_pos_mean']*100:5.2f}±{r['ss_pos_std']*100:5.2f}  "
            f"{r['ss_tilt_deg_mean']:9.2f}  "
            f"{r['chatter_mean']:8.4f}  "
            f"{r['thrust_mean']:9.2f}  "
            f"{r['success_mean']*100:5.0f}%  "
            f"{r['t_us_mean']:7.1f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20, help="Number of test seeds per scenario")
    ap.add_argument("--quick", action="store_true", help="Fast 2-seed sanity check")
    ap.add_argument("--all-smc", action="store_true", help="Also run smc_sign and smc_bl")
    ap.add_argument("--drl-runs", type=Path, default=ROOT / "drl" / "runs")
    args = ap.parse_args()

    n_seeds = 2 if args.quick else args.seeds
    controllers = build_controllers(args.drl_runs, include_all_smc=args.all_smc)
    if not controllers:
        raise RuntimeError("No controllers loaded. Check paths.")

    all_rows = []
    for name, (family, factory) in controllers.items():
        print(f"Evaluating {name} ({n_seeds} seeds x {len(SCENARIOS)} scenarios)...")
        for scen_name, env_kwargs in SCENARIOS.items():
            for seed in range(n_seeds):
                ctrl = factory()
                m = run_episode(ctrl, env_kwargs, seed)
                m["controller"] = name
                m["family"] = family
                m["scenario"] = scen_name
                all_rows.append(m)

    # Individual summary + pooled SAC summary (all 3 DRL seeds combined)
    summary_rows = summarise(all_rows, group_key="controller")
    for stage in ("none", "const"):
        stage_rows = [r for r in all_rows if r["family"] == f"drl_{stage}"]
        if stage_rows:
            pooled = summarise(
                [{**r, "pooled": f"sac_{stage}_ALL"} for r in stage_rows],
                group_key="pooled",
            )
            summary_rows.extend(pooled)

    write_csv(OUT_DIR / "episodes.csv", all_rows)
    write_csv(OUT_DIR / "summary.csv", summary_rows)
    print_table(summary_rows)
    print(f"\nSaved results to {OUT_DIR / 'summary.csv'} and {OUT_DIR / 'episodes.csv'}")


if __name__ == "__main__":
    main()