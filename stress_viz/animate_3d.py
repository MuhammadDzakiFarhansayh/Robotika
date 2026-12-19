"""Side-by-side 3D animation: Classical (SMC+DOB) vs DRL (SAC) station keeping against a current.

Both controllers run the SAME episode (same seed -> same initial pose, same drag/added-mass draw,
same current). The current is drawn as drifting particles; the ROV is drawn as a box with its true
attitude (so roll/pitch tilt caused by the current is visible).

Usage (from repo root):
    python stress_viz/animate_3d.py                                   # default demo -> videos/
    python stress_viz/animate_3d.py --smc smc_dob_6dof --sac s1_const --speed 0.5 --seed 4 \
        --out videos/stress_05.mp4
    python stress_viz/animate_3d.py --mode time_varying --speed 0.45 --noise 0.01
    python stress_viz/animate_3d.py --frame 200 --out still.png       # one still image only
Requires ffmpeg on PATH for .mp4 (falls back to GIF via Pillow if the name ends with .gif).
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from common5 import make_pair, rollout, ROOT  # noqa: E402
from auv_sim.quat import quat_to_rot  # noqa: E402

C_SMC, C_SAC, C_REF, C_CUR = "#2B6CB0", "#C53030", "#2F855A", "#63B3ED"
SMC_LABEL = {"smc_dob": "SMC + DOB (4-DOF: X,Y,Z,yaw)", "smc_dob_6dof": "SMC + DOB (6-DOF)",
             "smc_bl": "SMC, boundary layer (no DOB)", "smc_sign": "SMC, sign (no DOB)"}

# BlueROV2-Heavy-ish box, body frame (x fwd, y starboard, z down) [m]
L, W, H = 0.46, 0.34, 0.25
_c = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
_FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
_FACE_COL = ["#4A5568", "#F6AD55", "#718096", "#718096", "#A0AEC0", "#2D3748"]  # face 1 = bow (x+)


def to_disp(p_ned):
    """NED -> display frame (x = East, y = North, z = Up)."""
    p = np.asarray(p_ned)
    return np.stack([p[..., 1], p[..., 0], -p[..., 2]], axis=-1)


def box_faces(p, q):
    R = quat_to_rot(q)
    v = to_disp(p + _c @ R.T)
    return [v[f] for f in _FACES]


def run(kind, key, a, seed):
    ctrl, env = make_pair(kind, key, dict(current_mode=a.mode, current_speed_max=max(a.speed, 1e-6),
                                          drag_uncertainty=0.2, added_mass_uncertainty=0.1,
                                          max_steps=int(a.duration / 0.05)),
                          current_speed=a.speed, noise=a.noise, noise_seed=10_000 + seed)
    m, T = rollout(ctrl, env, seed, log=True)
    return m, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smc", default="smc_dob", help="SMC preset (smc_dob | smc_dob_6dof | smc_bl | smc_sign)")
    ap.add_argument("--sac", default="s1_const", help="SAC run folder in drl/runs")
    ap.add_argument("--mode", default="constant", choices=["none", "constant", "time_varying"])
    ap.add_argument("--speed", type=float, default=0.3, help="current magnitude [m/s]")
    ap.add_argument("--noise", type=float, default=0.0, help="sensor-noise level (see stress_test.py)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--playback", type=float, default=1.0, help="x real time")
    ap.add_argument("--title", default=None)
    ap.add_argument("--frame", type=int, default=None, help="render only this step as PNG")
    ap.add_argument("--out", default=str(ROOT / "videos" / "side_by_side.mp4"))
    a = ap.parse_args()

    m1, A = run("smc", a.smc, a, a.seed)
    m2, B = run("sac", a.sac, a, a.seed)
    for nm, m in (("SMC", m1), ("SAC", m2)):
        print(f"{nm}: ss_err={m['ss_pos']*100:.2f} cm  ss_tilt={m['ss_tilt_deg']:.1f} deg  "
              f"max_tilt={m['max_tilt_deg']:.1f} deg  thrust={m['thrust']:.1f} N  success={m['success']}")
    cur = A["cur"][0]
    trajs = [(A, SMC_LABEL.get(a.smc, a.smc), C_SMC, m1), (B, f"SAC (DRL, {a.sac})", C_SAC, m2)]
    n = min(len(A["t"]), len(B["t"]))
    t = A["t"][:n]

    # ------------------------------------------------------------------ figure layout (1280x720)
    plt.rcParams.update({"font.size": 9, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    ax3 = [fig.add_axes([0.0 + i * 0.5, 0.29, 0.5, 0.63], projection="3d") for i in range(2)]
    axe, axt, axf = (fig.add_axes([0.05 + i * 0.325, 0.075, 0.27, 0.17]) for i in range(3))

    title = a.title or (f"Station keeping against a {a.mode.replace('_', '-')} current "
                        f"|v_c| = {np.linalg.norm(cur):.2f} m/s" + (f", sensor noise {a.noise}" if a.noise else "")
                        + f"   (same seed {a.seed} for both controllers)")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.975)

    ref = to_disp(A["p_ref"])
    span = 1.2
    rng = np.random.default_rng(0)
    parts0 = rng.uniform(-span, span, size=(260, 3))
    cur_d = to_disp(cur)
    cur_dir = cur_d / max(np.linalg.norm(cur_d), 1e-9)

    art = []
    for ax, (T, lab, col, m) in zip(ax3, trajs):
        ax.set_xlim(ref[0] - span, ref[0] + span)
        ax.set_ylim(ref[1] - span, ref[1] + span)
        ax.set_zlim(ref[2] - span, ref[2] + span)
        ax.set_box_aspect((1, 1, 1), zoom=1.12)
        ax.set_xlabel("East [m]", labelpad=-6)
        ax.set_ylabel("North [m]", labelpad=-6)
        ax.set_zlabel("Up [m]", labelpad=-6)
        ax.tick_params(labelsize=7, pad=-2)
        ax.view_init(elev=22, azim=-58)
        ax.set_title(lab, color=col, fontsize=12, pad=0)
        # target + tolerance sphere
        ax.scatter(*ref, color=C_REF, s=60, marker="X", depthshade=False)
        u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
        ax.plot_wireframe(ref[0] + 0.2 * np.cos(u) * np.sin(v), ref[1] + 0.2 * np.sin(u) * np.sin(v),
                          ref[2] + 0.2 * np.cos(v), color=C_REF, lw=0.4, alpha=0.35)
        # current arrow (fixed, at the corner)
        o = ref + np.array([-span * 0.75, -span * 0.75, span * 0.55])
        if np.linalg.norm(cur) > 1e-6:
            ax.quiver(*o, *(cur_dir * 0.6), color="#3182CE", lw=2.2, arrow_length_ratio=0.25)
            ax.text(*(o + cur_dir * 0.7), "current", color="#3182CE", fontsize=8)
        P = to_disp(T["pos"])
        trail, = ax.plot([], [], [], color=col, lw=1.3, alpha=0.8)
        sc = ax.scatter(parts0[:, 0] + ref[0], parts0[:, 1] + ref[1], parts0[:, 2] + ref[2],
                        s=2, color=C_CUR, alpha=0.45, depthshade=False)
        box = Poly3DCollection(box_faces(T["pos"][0], T["q"][0]), facecolors=_FACE_COL,
                               edgecolors="k", linewidths=0.4, alpha=0.95)
        ax.add_collection3d(box)
        txt = ax.text2D(0.06, 0.80, "", transform=ax.transAxes, fontsize=9.5, family="monospace",
                        bbox=dict(fc="white", ec=col, alpha=0.85, boxstyle="round,pad=0.3"))
        art.append(dict(T=T, P=P, trail=trail, sc=sc, box=box, txt=txt))

    # bottom plots (full curves faint, progressive curves bold, moving cursor)
    def strip(ax, key, ylabel, scale=1.0, logy=False, ttl=""):
        lines = []
        for T, lab, col, _ in trajs:
            y = T[key][:n] * scale
            ax.plot(t, y, color=col, lw=0.8, alpha=0.18)
            ln, = ax.plot([], [], color=col, lw=1.6, label=lab.split(" (")[0])
            lines.append((ln, y))
        if logy:
            ax.set_yscale("log")
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("time [s]", labelpad=0)
        ax.set_title(ttl or ylabel, fontsize=9.5)
        ax.grid(alpha=0.3)
        cur_line = ax.axvline(0, color="k", lw=0.8)
        return lines, cur_line

    for T, *_ in trajs:
        T["f_tot"] = np.sum(np.abs(T["f"]), axis=1)
        T["e_cm"] = np.maximum(T["e"], 1e-4)
    le, ce = strip(axe, "e_cm", "", 100, True, "Position error [cm] (log)")
    axe.axhline(20, color="gray", ls="--", lw=0.8)
    axe.legend(fontsize=7.5, loc="upper right")
    lt, ct = strip(axt, "tilt", "", 1, False, "Tilt (roll/pitch) [deg]")
    lf, cf = strip(axf, "f_tot", "", 1, False, "Total thruster force [N]")
    groups = [(le, ce), (lt, ct), (lf, cf)]

    def draw(k):
        tk = t[k]
        for d in art:
            T, P = d["T"], d["P"]
            j0 = max(0, k - 120)
            d["trail"].set_data_3d(P[j0:k + 1, 0], P[j0:k + 1, 1], P[j0:k + 1, 2])
            d["box"].set_verts(box_faces(T["pos"][k], T["q"][k]))
            shift = (cur_d * tk * 2.0)  # particles drift with the current (x2 to make motion visible)
            pp = (parts0 + shift + span) % (2 * span) - span + ref
            d["sc"]._offsets3d = (pp[:, 0], pp[:, 1], pp[:, 2])
            d["txt"].set_text(f"t = {tk:5.2f} s\n|e_pos| = {T['e'][k]*100:6.2f} cm\n"
                              f"tilt    = {T['tilt'][k]:6.1f} deg\nthrust  = {T['f_tot'][k]:6.1f} N")
        for lines, cl in groups:
            for ln, y in lines:
                ln.set_data(t[:k + 1], y[:k + 1])
            cl.set_xdata([tk, tk])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.frame is not None:
        draw(min(a.frame, n - 1))
        fig.savefig(out, dpi=100)
        print("saved", out)
        return

    step = max(1, int(round((1 / a.fps) / 0.05 * a.playback)))
    frames = list(range(0, n, step))
    if out.suffix == ".gif" or not shutil.which("ffmpeg"):
        from matplotlib.animation import FuncAnimation, PillowWriter
        out = out.with_suffix(".gif")
        FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=a.fps))
    else:
        w, h = fig.canvas.get_width_height()
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                                 "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                                 "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)],
                                stdin=subprocess.PIPE)
        for i, k in enumerate(frames):
            draw(k)
            fig.canvas.draw()
            proc.stdin.write(fig.canvas.buffer_rgba().tobytes())
            if i % 50 == 0:
                print(f"  frame {i}/{len(frames)}")
        proc.stdin.close()
        proc.wait()
    print("saved", out)


if __name__ == "__main__":
    main()
