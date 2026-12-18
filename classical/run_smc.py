"""Eksperimen kontroler SMC (+DOB): multi-seed, ablation, sweep parameter, dan grafik.

Contoh:
    python run_smc.py --quick                       # cek cepat 1 episode per varian
    python run_smc.py --all --seeds 20              # semua eksperimen -> results/ (CSV + PNG)
    python run_smc.py --preset smc_dob --current constant --seeds 10

Hasil:
    results/summary.csv        mean & std tiap (varian, skenario)
    results/episodes.csv       metrik per episode
    results/sweep_phi.csv      trade-off boundary layer Phi (akurasi vs chattering)
    results/sweep_L.csv        pengaruh gain observer L
    results/fig_*.png          grafik untuk laporan
"""
import argparse
import csv
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from smc import SMCController, SMCParams, PRESETS
from auv_sim.quat import quat_to_rot, quat_to_euler

OUT = Path(__file__).resolve().parent / "results"

# Skenario uji. S4 sengaja di luar rentang "latihan" (arus 0-0,3 m/s, drag +-20%)
SCENARIOS = {
    "S1_none":     dict(current_mode="none"),
    "S2_constant": dict(current_mode="constant", current_speed_max=0.3),
    "S3_timevar":  dict(current_mode="time_varying", current_speed_max=0.3),
    "S4_stress":   dict(current_mode="time_varying", current_speed_max=0.45,
                        drag_uncertainty=0.4, added_mass_uncertainty=0.2),
}
VARIANTS = ["smc_sign", "smc_bl", "smc_dob", "smc_dob_6dof"]


def run_episode(params, env_kwargs, seed, log=False):
    """Satu episode. Mengembalikan dict metrik (+ log time series bila log=True)."""
    ctrl = SMCController(params)
    env = ctrl.make_env(env_kwargs)
    obs, info = env.reset(seed=seed)
    dt = env.unwrapped.ep.dt
    rec = {k: [] for k in ("t", "e_pos", "e_ang", "yaw_err", "rp", "cmd", "f", "d_hat", "tau_app",
                           "state", "current", "sat", "e_pos_vec")}
    terminated = False
    while True:
        cmd = ctrl.act(obs)
        obs, r, term, trunc, info = env.step(cmd)
        rp = np.degrees(quat_to_euler(obs[3:7]))
        rec["t"].append(info["t"]); rec["e_pos"].append(info["e_pos_norm"]); rec["e_ang"].append(info["e_ang"])
        rec["yaw_err"].append(rp[2]); rec["rp"].append(rp[:2]); rec["cmd"].append(cmd)
        rec["f"].append(info["thruster_force"]); rec["d_hat"].append(info["d_hat"])
        rec["tau_app"].append(info["tau_app"]); rec["state"].append(info["state"])
        rec["current"].append(info["current_ned"]); rec["sat"].append(info["alloc_saturated"])
        rec["e_pos_vec"].append(-obs[0:3])
        if term or trunc:
            terminated = bool(term)
            break
    a = {k: np.asarray(v) for k, v in rec.items()}
    n = len(a["t"])
    tail = slice(int(0.75 * n), n)                           # 5 detik terakhir (dari 20 s)
    cmd = a["cmd"]
    m = dict(
        seed=seed,
        failed=int(terminated),
        rmse_pos=float(np.sqrt(np.mean(a["e_pos"] ** 2))),
        ss_pos=float(np.mean(a["e_pos"][tail])),             # error posisi tunak [m]
        ss_yaw_deg=float(np.mean(np.abs(a["yaw_err"][tail]))),
        ss_tilt_deg=float(np.mean(np.linalg.norm(a["rp"][tail], axis=1))),  # kemiringan roll/pitch
        settle_s=float(_settling_time(a["t"], a["e_pos"], 0.2)),
        chatter=float(np.mean(np.abs(np.diff(cmd, axis=0)))),  # total variation aksi / langkah
        thrust=float(np.mean(np.sum(np.abs(a["f"]), axis=1))),  # rata2 jumlah |gaya| thruster [N]
        sat_frac=float(np.mean(a["sat"])),
        success=int(a["e_pos"][-1] < 0.2 and a["e_ang"][-1] < 0.2),
        t_us=float(np.mean(ctrl.compute_time) * 1e6),
    )
    if log:
        m["log"] = a
        m["dt"] = dt
        m["d_true"] = _true_disturbance(ctrl, a, dt)
    return m


def _settling_time(t, e, tol):
    """Waktu pertama setelah itu error selalu < tol (inf bila tidak pernah)."""
    out = np.where(e >= tol)[0]
    if len(out) == 0:
        return 0.0
    if out[-1] == len(e) - 1:
        return float("inf")
    return float(t[out[-1] + 1])


def _true_disturbance(ctrl, a, dt):
    """'Gangguan sebenarnya' (hanya untuk grafik): d = M nu_dot + n(nu,q) - tau_app (model nominal)."""
    nu = a["state"][:, 7:]
    d = np.zeros_like(nu)
    for k in range(len(nu) - 1):
        R = quat_to_rot(a["state"][k, 3:7])
        d[k] = ctrl.M @ ((nu[k + 1] - nu[k]) / dt) + ctrl._n(nu[k], R) - a["tau_app"][k + 1]
    d[-1] = d[-2]
    return d


# ---------------------------------------------------------------------- batch helpers
def _job(args):
    name, params, scen, seed = args
    m = run_episode(params, SCENARIOS[scen], seed)
    m.update(variant=name, scenario=scen)
    return m


METRICS = ["rmse_pos", "ss_pos", "ss_yaw_deg", "ss_tilt_deg", "settle_s", "chatter", "thrust",
           "sat_frac", "success", "failed", "t_us"]


def summarise(rows, keys=("variant", "scenario")):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        row = dict(zip(keys, g), n=len(rs))
        for mtr in METRICS:
            v = np.array([r[mtr] for r in rs], float)
            fin = v[np.isfinite(v)]
            row[mtr + "_mean"] = float(np.mean(fin)) if len(fin) else float("inf")
            row[mtr + "_std"] = float(np.std(fin)) if len(fin) else 0.0
        out.append(row)
    return out


def write_csv(path, rows):
    rows = [{k: v for k, v in r.items() if k != "log"} for r in rows]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_main(seeds, procs):
    jobs = [(v, PRESETS[v], s, k) for v in VARIANTS for s in SCENARIOS for k in range(seeds)]
    with Pool(procs) as pool:
        rows = pool.map(_job, jobs)
    write_csv(OUT / "episodes.csv", rows)
    summ = summarise(rows)
    write_csv(OUT / "summary.csv", summ)
    return summ


def run_sweeps(seeds, procs):
    scen = "S2_constant"
    jobs, labels = [], []
    for phi in [1e-3, 3e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:
        for dob in (False, True):
            base = PRESETS["smc_dob"] if dob else PRESETS["smc_bl"]
            p = replace(base, phi=(phi,) * 3 + (2 * phi,) * 3)
            name = f"phi={phi}|dob={int(dob)}"
            jobs += [(name, p, scen, k) for k in range(seeds)]
    with Pool(procs) as pool:
        rows = pool.map(_job, jobs)
    for r in rows:
        phi, dob = r["variant"].split("|")
        r["phi"], r["dob"] = float(phi[4:]), int(dob[4:])
    write_csv(OUT / "sweep_phi.csv", summarise(rows, ("phi", "dob")))

    jobs = []
    for L in [0.3, 1.0, 3.0, 10.0, 19.0]:
        p = replace(PRESETS["smc_dob"], L=(L,) * 6)
        jobs += [(f"{L}", p, "S3_timevar", k) for k in range(seeds)]
    with Pool(procs) as pool:
        rows = pool.map(_job, jobs)
    for r in rows:
        r["L"] = float(r["variant"])
    write_csv(OUT / "sweep_L.csv", summarise(rows, ("L",)))


# ---------------------------------------------------------------------- figures
def figures(seed=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    colors = {"smc_sign": "#d1495b", "smc_bl": "#edae49", "smc_dob": "#00798c", "smc_dob_6dof": "#30638e"}
    labels = {"smc_sign": "SMC (sign)", "smc_bl": "SMC + boundary layer",
              "smc_dob": "SMC + BL + DOB", "smc_dob_6dof": "SMC + BL + DOB (6-DOF)"}
    scen = SCENARIOS["S2_constant"]
    eps = {v: run_episode(PRESETS[v], scen, seed, log=True) for v in VARIANTS}

    # 1) Error posisi & kemiringan
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
    for v, m in eps.items():
        t = m["log"]["t"]
        ax[0].semilogy(t, np.maximum(m["log"]["e_pos"], 1e-5), color=colors[v], label=labels[v], lw=1)
        ax[1].plot(t, np.linalg.norm(m["log"]["rp"], axis=1), color=colors[v], lw=1)
    ax[0].axhline(0.2, ls="--", color="gray", lw=0.8)
    ax[0].set(xlabel="t [s]", ylabel=r"$\|e_p\|$ [m]", title="Position error (constant current)")
    ax[1].set(xlabel="t [s]", ylabel="roll/pitch tilt [deg]", title="Attitude tilt")
    ax[0].legend(fontsize=6)
    fig.savefig(OUT / "fig_error.png"); plt.close(fig)

    # 2) Chattering: perintah thruster
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for i, v in enumerate(["smc_sign", "smc_dob"]):
        t = eps[v]["log"]["t"]
        ax[i].plot(t, eps[v]["log"]["cmd"][:, :4], lw=0.6)
        ax[i].set(xlabel="t [s]", title=f"{labels[v]}: horizontal thruster cmd", xlim=(0, 20))
    ax[0].set_ylabel("command V [-1,1]")
    fig.savefig(OUT / "fig_chattering.png"); plt.close(fig)

    # 3) Estimasi gangguan DOB vs "gangguan sebenarnya" (time-varying current)
    m = run_episode(PRESETS["smc_dob"], SCENARIOS["S3_timevar"], seed, log=True)
    t, dh, dtrue = m["log"]["t"], m["log"]["d_hat"], m["d_true"]
    k = np.ones(5) / 5
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for i, (j, nm) in enumerate([(0, "surge X [N]"), (1, "sway Y [N]"), (2, "heave Z [N]")]):
        ax[i].plot(t, np.convolve(dtrue[:, j], k, "same"), color="gray", lw=1, label="true d (nominal model)")
        ax[i].plot(t, dh[:, j], color="#00798c", lw=1, label=r"$\hat d$ (NDO)")
        ax[i].set(xlabel="t [s]", title=nm)
    ax[0].legend(fontsize=6)
    fig.savefig(OUT / "fig_dob.png"); plt.close(fig)

    # 4) Trade-off Phi
    p = OUT / "sweep_phi.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p)))
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4))
        for dob, c, lab in [(0, "#edae49", "SMC + BL"), (1, "#00798c", "SMC + BL + DOB")]:
            rr = sorted([r for r in rows if int(r["dob"]) == dob], key=lambda r: float(r["phi"]))
            phi = [float(r["phi"]) for r in rr]
            ax[0].errorbar(phi, [float(r["ss_pos_mean"]) * 100 for r in rr],
                           yerr=[float(r["ss_pos_std"]) * 100 for r in rr], color=c, marker="o", ms=3, label=lab)
            ax[1].plot(phi, [float(r["chatter_mean"]) for r in rr], color=c, marker="o", ms=3, label=lab)
        for a_ in ax:
            a_.set_xscale("log"); a_.set_xlabel(r"boundary layer $\Phi$ [m/s]")
        ax[1].set_yscale("log")
        ax[0].set(ylabel="steady-state position error [cm]", title="Accuracy")
        ax[1].set(ylabel="chattering (mean |ΔV| / step)", title="Chattering")
        ax[0].legend(fontsize=6)
        fig.savefig(OUT / "fig_phi_tradeoff.png"); plt.close(fig)


def print_summary(summ):
    print(f"{'variant':14s}{'scenario':13s}{'RMSE[m]':>14s}{'ss_pos[cm]':>14s}{'tilt[deg]':>11s}"
          f"{'chatter':>10s}{'thrust[N]':>11s}{'success':>9s}{'fail':>6s}")
    for r in summ:
        print(f"{r['variant']:14s}{r['scenario']:13s}"
              f"{r['rmse_pos_mean']:7.3f}±{r['rmse_pos_std']:.3f}"
              f"{100*r['ss_pos_mean']:8.2f}±{100*r['ss_pos_std']:.2f}"
              f"{r['ss_tilt_deg_mean']:11.2f}{r['chatter_mean']:10.4f}{r['thrust_mean']:11.1f}"
              f"{r['success_mean']:9.2f}{r['failed_mean']:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="semua varian x skenario + sweep + grafik")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--preset", default=None, choices=list(PRESETS))
    ap.add_argument("--current", default="constant", choices=["none", "constant", "time_varying"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--figs-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.quick:
        for v in VARIANTS:
            m = run_episode(PRESETS[v], SCENARIOS["S2_constant"], 0)
            print(v, {k: round(m[k], 4) for k in METRICS})
    elif args.preset:
        rows = [run_episode(PRESETS[args.preset], dict(current_mode=args.current), s) for s in range(args.seeds)]
        for r in rows:
            r.update(variant=args.preset, scenario=args.current)
        print_summary(summarise(rows))
    elif args.figs_only:
        figures()
    elif args.all:
        print_summary(run_main(args.seeds, args.procs))
        run_sweeps(max(5, args.seeds // 2), args.procs)
        figures()
        print(f"Selesai. Hasil di {OUT}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
