"""Lihat robot yang dikendalikan policy SAC (animasi 3D + grafik).

Bisa dipakai saat training masih jalan (memakai best_model.zip terakhir yang tersimpan).

Contoh:
    python lihat_policy.py --run runs/s0_none
    python lihat_policy.py --run runs/s0_const --current constant --seed 5
    python lihat_policy.py --run runs/s0_const --current constant --save demo.gif
    python lihat_policy.py --random            # pembanding: aksi acak (belum belajar)
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from common import make_env
from _paths import ensure_auv_sim  # noqa: F401
from auv_sim.quat import quat_to_euler


def run_episode(ctrl, env, seed):
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    p_ref, yaw_ref = base.reference(0.0)
    log = dict(t=[], pos=[], yaw=[], e=[], f=[], cur=[])
    done = False
    while not done:
        a = env.action_space.sample() if ctrl is None else ctrl.act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        log["t"].append(info["t"])
        log["pos"].append(info["state"][:3].copy())
        log["yaw"].append(quat_to_euler(info["state"][3:7])[2])
        log["e"].append(info["e_pos_norm"])
        log["f"].append(info["thruster_force"].copy())
        log["cur"].append(info["current_ned"].copy())
    out = {k: np.array(v) for k, v in log.items()}
    out["p_ref"], out["term"] = np.asarray(p_ref), term
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, default=None, help="folder hasil training (berisi best_model.zip)")
    ap.add_argument("--model", choices=["best", "final"], default="best")
    ap.add_argument("--random", action="store_true", help="pakai aksi acak (pembanding)")
    ap.add_argument("--current", choices=["none", "constant", "time_varying"], default="constant")
    ap.add_argument("--speed-max", type=float, default=0.3, help="kecepatan arus maks [m/s]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=2.0, help="kecepatan putar animasi (x real-time)")
    ap.add_argument("--save", type=str, default=None, help="simpan animasi, mis. demo.gif")
    a = ap.parse_args()

    env_kwargs = dict(current_mode=a.current, current_speed_max=a.speed_max)
    if a.random or a.run is None:
        ctrl, env, title = None, make_env(env_kwargs), "aksi acak (belum belajar)"
    else:
        from common import SACController
        ctrl = SACController(a.run, "best_model.zip" if a.model == "best" else "final_model.zip")
        env, title = ctrl.make_env(env_kwargs), f"SAC: {a.run}"

    d = run_episode(ctrl, env, a.seed)
    pos, p_ref, t = d["pos"], d["p_ref"], d["t"]
    cur = d["cur"][0]
    print(f"durasi {t[-1]:.1f} s | arus {np.linalg.norm(cur):.2f} m/s | "
          f"error akhir {d['e'][-1]:.3f} m | rata-rata error 5 s terakhir "
          f"{d['e'][t > t[-1] - 5].mean():.3f} m" + (" | KELUAR BATAS" if d["term"] else ""))

    # Plot: NED (z ke bawah) -> tampilkan sumbu vertikal sebagai -kedalaman
    def up(p):
        return np.stack([p[..., 0], p[..., 1], -p[..., 2]], axis=-1)

    P, R = up(pos), up(p_ref)
    fig = plt.figure(figsize=(12, 6))
    fig.suptitle(f"{title} | arus {np.linalg.norm(cur):.2f} m/s | seed {a.seed}")
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    axe = fig.add_subplot(2, 2, 2)
    axf = fig.add_subplot(2, 2, 4)

    span = max(1.5, np.abs(P - R).max() + 0.3)
    ax3.set_xlim(R[0] - span, R[0] + span)
    ax3.set_ylim(R[1] - span, R[1] + span)
    ax3.set_zlim(R[2] - span, R[2] + span)
    ax3.set_xlabel("x utara [m]"); ax3.set_ylabel("y timur [m]"); ax3.set_zlabel("tinggi (−kedalaman) [m]")
    ax3.scatter(*R, color="green", s=80, marker="x", label="target")
    if np.linalg.norm(cur) > 1e-6:
        c = up(cur) / np.linalg.norm(cur) * span * 0.6
        o = R + np.array([0.0, 0.0, span * 0.7]) - c / 2       # panah arus di atas target
        ax3.quiver(*o, *c, color="tab:blue", label="arah arus")
    trail, = ax3.plot([], [], [], color="tab:orange", lw=1, label="lintasan")
    dot, = ax3.plot([], [], [], "o", color="tab:red", ms=8, label="robot")
    head = [None]
    ax3.legend(loc="upper right", fontsize=8)

    axe.plot(t, d["e"], color="tab:red")
    axe.axhline(0.2, ls="--", color="gray", lw=0.8)
    axe.set_ylabel("error posisi [m]")
    axe.set_title("garis putus = toleransi 0,2 m", fontsize=9)
    vline_e = axe.axvline(0, color="k", lw=0.8)
    axf.plot(t, d["f"], lw=0.8)
    axf.set_ylabel("gaya thruster [N]"); axf.set_xlabel("waktu [s]")
    vline_f = axf.axvline(0, color="k", lw=0.8)
    fig.tight_layout()

    def update(k):
        trail.set_data(P[:k + 1, 0], P[:k + 1, 1]); trail.set_3d_properties(P[:k + 1, 2])
        dot.set_data([P[k, 0]], [P[k, 1]]); dot.set_3d_properties([P[k, 2]])
        if head[0] is not None:
            head[0].remove()
        yaw = d["yaw"][k]
        head[0] = ax3.quiver(*P[k], np.cos(yaw) * 0.5, np.sin(yaw) * 0.5, 0, color="tab:red")
        vline_e.set_xdata([t[k], t[k]]); vline_f.set_xdata([t[k], t[k]])
        return trail, dot

    dt = t[1] - t[0] if len(t) > 1 else 0.05
    step = 2  # gambar tiap 2 langkah supaya ringan
    anim = FuncAnimation(fig, update, frames=range(0, len(t), step),
                         interval=1000 * dt * step / a.speed, blit=False, repeat=True)
    if a.save:
        fps = int(round(a.speed / (dt * step)))
        anim.save(a.save, fps=min(fps, 30))
        print("tersimpan:", a.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
