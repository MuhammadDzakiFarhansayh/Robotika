"""Build the demo video (<= 4 min, 1280x720, silent with on-screen text) from slides + animations.

Prerequisites (run first, from repo root):
    python stress_viz/stress_test.py --seeds 20
    python stress_viz/animate_3d.py --smc smc_dob --out videos/side_by_side_4dof_v03.mp4
    python stress_viz/animate_3d.py --smc smc_dob_6dof --sac s1_const --mode time_varying --speed 0.5 \
        --noise 0.01 --seed 1 --out videos/stress_6dof_v05_noise.mp4
Then:
    python stress_viz/make_video.py --group "Group 7" --members "Name1 (NIM), Name2 (NIM), ..."
    -> videos/demo_video.mp4  (+ videos/slides/*.png)
Narration script with matching timestamps: stress_viz/VIDEO_SCRIPT.md. To add a recorded voice-over:
    ffmpeg -i videos/demo_video.mp4 -i voice.m4a -c:v copy -c:a aac -shortest videos/demo_video_voice.mp4
"""
import argparse
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "videos"
SL = VID / "slides"
NAVY, BLUE, RED, GRAY = "#1A365D", "#2B6CB0", "#C53030", "#4A5568"
REPO = "github.com/MuhammadDzakiFarhansayh/Robotika"

plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})


def slide(name, title, bullets=(), image=None, eqs=(), subtitle=None, img_box=None, footer=True):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.patches.append(plt.Rectangle((0, 0.87), 1, 0.13, transform=fig.transFigure, color=NAVY))
    fig.text(0.04, 0.925, title, color="white", fontsize=26, fontweight="bold", va="center")
    if subtitle:
        fig.text(0.04, 0.82, subtitle, color=GRAY, fontsize=15, style="italic", va="center")
    y = 0.76 if subtitle else 0.80
    text_w = 0.46 if image is not None else 0.92
    wrap = 48 if image is not None else 95
    for b in bullets:
        lvl = 1 if b.startswith("  ") else 0
        lines = textwrap.wrap(b.strip(), wrap - 4 * lvl)
        for i, ln in enumerate(lines):
            prefix = ("•  " if lvl == 0 else "–  ") if i == 0 else "    "
            fig.text(0.05 + 0.03 * lvl, y, prefix + ln, fontsize=17 if lvl == 0 else 15,
                     color="black" if lvl == 0 else GRAY, va="top")
            y -= 0.058 if lvl == 0 else 0.052
        y -= 0.012
    for e in eqs:
        fig.text(0.05, y, e, fontsize=18, color=BLUE, va="top")
        y -= 0.075
    if image is not None:
        box = img_box or [0.52, 0.10, 0.45, 0.72]
        ax = fig.add_axes(box)
        ax.imshow(mpimg.imread(image))
        ax.axis("off")
    if footer:
        fig.text(0.04, 0.025, "EL4033 Robotics 2026/27  |  " + REPO, fontsize=10, color=GRAY)
    _ = text_w
    p = SL / f"{name}.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def full_image_slide(name, title, image, caption):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.patches.append(plt.Rectangle((0, 0.90), 1, 0.10, transform=fig.transFigure, color=NAVY))
    fig.text(0.04, 0.95, title, color="white", fontsize=24, fontweight="bold", va="center")
    ax = fig.add_axes([0.03, 0.17, 0.94, 0.71])
    ax.imshow(mpimg.imread(image))
    ax.axis("off")
    for i, ln in enumerate(textwrap.wrap(caption, 120)):
        fig.text(0.5, 0.115 - i * 0.045, ln, fontsize=15, ha="center", va="top")
    p = SL / f"{name}.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def build_slides(group, members):
    S = []
    # 1 title
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=NAVY)
    fig.text(0.5, 0.64, "Station Keeping of a BlueROV2 AUV\nunder Unknown Ocean Currents",
             color="white", fontsize=38, fontweight="bold", ha="center", va="center", linespacing=1.3)
    fig.text(0.5, 0.45, "Sliding Mode Control + Disturbance Observer   vs   Soft Actor-Critic (Deep RL)",
             color="#BEE3F8", fontsize=19, ha="center")
    fig.text(0.5, 0.33, f"EL4033 Robotics 2026/27  —  {group}", color="white", fontsize=17, ha="center")
    for i, ln in enumerate(textwrap.wrap(members, 110)):
        fig.text(0.5, 0.27 - i * 0.04, ln, color="#E2E8F0", fontsize=13, ha="center")
    fig.text(0.5, 0.08, REPO, color="#90CDF4", fontsize=13, ha="center")
    p = SL / "01_title.png"
    fig.savefig(p, dpi=100, facecolor=NAVY)
    plt.close(fig)
    S.append((p, 8))

    S.append((slide("02_problem", "Problem", [
        "Robot: BlueROV2 Heavy, 6-DOF, 8 thrusters (max ≈ 30 N each, 3rd-order lag)",
        "Task: hold a fixed position (depth 5 m) and heading — station keeping",
        "Disturbance: ocean current, UNKNOWN to the controller (constant or time-varying), plus ±20 % drag and ±10 % added-mass uncertainty",
        "Input: 13-D observation (body-frame position error, error quaternion, body velocities)",
        "Output: 8 thruster commands in [−1, 1]",
        "Metrics: steady-state error, tilt, thrust (energy), chattering, success rate (|e| < 20 cm and attitude error < 0.2 rad)",
    ]), 20))

    S.append((slide("03_model", "System model (Fossen 2021, von Benzon et al. 2022)", [
        "Kinematics with quaternions, dynamics written in relative velocity ν_r = ν − ν_c",
        "Current: irrotational, constant or Ornstein–Uhlenbeck process in NED",
        "Thrusters: polynomial F(V) + 3rd-order lag K(s), saturation; pseudo-inverse allocation",
        "Gymnasium environment, RK4 integration, dt = 0.05 s, 20 s episodes",
    ], eqs=[r"$\dot{\eta} = J(q)\,\nu$",
            r"$M\dot{\nu} + C(\nu_r)\nu_r + D(\nu_r)\nu_r + g(q) = \tau = T\,F(V)$"]), 20))

    S.append((slide("04_smc", "Classical: Sliding Mode Control + Disturbance Observer", [
        "Sliding variable from the tracking error; s = 0 ⇒ error decays exponentially",
        "Model-based equivalent control + damping + boundary-layer switching (no chattering)",
        "Nonlinear DOB estimates current + model error and cancels it → small switching gain",
        "Lyapunov stable; computation ≈ 0.5 ms / step",
    ], eqs=[r"$s = \nu - \nu_r,\quad \nu_r = \nu_d - \Lambda e$",
            r"$\tau = M\dot\nu_r + C\nu_r + D\nu_r + g - \hat d - K_d s - K_s\,\mathrm{sat}(s/\Phi)$",
            r"$\dot{\hat d} = L\,(d - \hat d)$  (observer error dynamics)"]), 20))

    S.append((slide("05_sac", "Deep RL: Soft Actor-Critic (SAC)", [
        "Policy: MLP 256-256, outputs a normalised wrench (X, Y, Z, yaw) → same thruster allocation as SMC",
        "Observation: 13-D state + integral of error + previous action (23-D); current never observed",
        "Reward: −position/attitude error − velocity − energy − action rate + bonus inside tolerance",
        "Domain randomisation of current, drag, added mass and initial pose",
        "Curriculum: no current (200k steps) → constant current (300k steps); 3 training seeds",
        "Inference ≈ 0.5 ms / step on CPU",
    ]), 20))

    S.append((slide("06_setup", "Experiments", [
        "Same simulator, same seeds, same metrics for both methods (evaluate.py)",
        "S1 no current · S2 constant ≤ 0.3 m/s · S3 time-varying ≤ 0.3 m/s · S4 stress (0.45 m/s, drag ±40 %)",
        "Stress test (stress_test.py): current speed swept 0 → 0.6 m/s, sensor noise σ_p 0 → 4 cm",
        "20 seeds per point; SAC results pooled over 3 training seeds",
        "Next: side-by-side 3D animation, same episode for both controllers",
    ]), 12))
    S.append(("CLIP:side_by_side_4dof_v03.mp4", None))

    S.append((full_image_slide("07_bench1", "Benchmark (20 seeds): success and accuracy",
                               ROOT / "eval_results/figures/fig1_success_and_ss_error.png",
                               "SMC+DOB keeps sub-millimetre to millimetre error; SAC settles with a 6–17 cm offset. "
                               "6-DOF SMC is the only controller that succeeds in every scenario."), 15))
    S.append((full_image_slide("08_bench2", "Benchmark: control effort and chattering",
                               ROOT / "eval_results/figures/fig2_effort_and_chattering.png",
                               "SAC uses 2–6× more thrust and 40–140× more command chattering than SMC+DOB."), 12))
    S.append((full_image_slide("09_stress_current", "Stress test 1: current speed beyond the design range",
                               ROOT / "stress_results/fig_stress_current.png",
                               "Dotted line = training/design limit 0.3 m/s. SAC degrades smoothly but fails above it; "
                               "4-DOF SMC fails by tilting (roll/pitch not controlled); 6-DOF SMC holds up to 0.6 m/s."), 18))
    S.append((full_image_slide("10_stress_noise", "Stress test 2: sensor noise (current 0.2 m/s)",
                               ROOT / "stress_results/fig_stress_noise.png",
                               "SMC error grows linearly with noise (still ≈1 cm at σ_p = 4 cm). "
                               "SAC accuracy is unchanged, but its thrust triples and chattering rises ~4×."), 15))
    S.append(("CLIP:stress_6dof_v05_noise.mp4", None))

    S.append((slide("11_conclusion", "Conclusion & future work", [
        "SMC+DOB: highest accuracy, smooth commands, low energy, provable stability — needs a model",
        "SAC: model-free and competitive inside its training range, but steady-state offset, high effort, and it does not extrapolate to stronger currents",
        "Under-actuated control of roll/pitch (4-DOF) is the main failure mode for both: control all 6 DOF",
        "Future: noise-aware observer gains, SAC with recurrent policy / residual RL on top of SMC, path following, tether and real-pool tests",
    ]), 18))
    return S


def to_clip(img, sec, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(img), "-t", str(sec),
                    "-r", "20", "-vf", "scale=1280:720,format=yuv420p", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "20", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="Group <number>")
    ap.add_argument("--members", default="Member 1 · Member 2 · Member 3 · Member 4 · Member 5")
    ap.add_argument("--out", default=str(VID / "demo_video.mp4"))
    a = ap.parse_args()
    SL.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, (item, sec) in enumerate(build_slides(a.group, a.members)):
        if isinstance(item, str) and item.startswith("CLIP:"):
            src = VID / item[5:]
            seg = SL / f"seg_{i:02d}.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-r", "20",
                            "-vf", "scale=1280:720,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "20", str(seg)], check=True)
        else:
            seg = SL / f"seg_{i:02d}.mp4"
            to_clip(item, sec, seg)
        parts.append(seg)
    lst = SL / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(a.out)], check=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", a.out],
                         capture_output=True, text=True).stdout.strip()
    print(f"saved {a.out}  ({float(dur):.1f} s)")


if __name__ == "__main__":
    main()
