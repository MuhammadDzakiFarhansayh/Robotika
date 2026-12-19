# stress_viz: 3D visualisation, stress test & demo video (Person 5)

Uses the simulator (`auv-sim`), `classical/smc.py` and `drl/common.py` **without modifying them**.

## Files
| File | Purpose |
|---|---|
| `common5.py` | Shared helpers: `StressWrapper` (exact current magnitude + Gaussian sensor noise, inserted *below* the controller wrappers), `make_pair()`, `rollout()` (metrics from the true state) |
| `stress_test.py` | Sweep A: current speed 0–0.6 m/s. Sweep B: sensor noise σ_p 0–4 cm at 0.2 m/s. 20 seeds, same seeds for all controllers → `stress_results/` |
| `animate_3d.py` | Side-by-side 3D animation (SMC vs SAC, same episode/seed) with live error, tilt and thrust plots → `videos/*.mp4` |
| `make_video.py` | Builds the ≤4 min demo video from slides + animations → `videos/demo_video.mp4` |
| `VIDEO_SCRIPT.md` | Narration script with timestamps |
| `report_person5.tex` | Report text: Abstract, Introduction, Stress-test subsection, Conclusion & Future Work, BibTeX |

## Install & run (from repo root)
```bash
pip install -r drl/requirements.txt pandas      # numpy, gymnasium, torch, SB3, matplotlib
# ffmpeg must be on PATH for .mp4 output (otherwise animate_3d.py writes a GIF)

python stress_viz/stress_test.py --quick         # 2 seeds, ~1 min
python stress_viz/stress_test.py --seeds 20      # full run, ~8 min on 2 CPU cores
python stress_viz/stress_test.py --plot-only     # redraw figures from CSV

python stress_viz/animate_3d.py --smc smc_dob --out videos/side_by_side_4dof_v03.mp4
python stress_viz/animate_3d.py --smc smc_dob_6dof --out videos/side_by_side_6dof_v03.mp4
python stress_viz/animate_3d.py --smc smc_dob_6dof --sac s1_const --mode time_varying --speed 0.5 \
    --noise 0.01 --seed 1 --out videos/stress_6dof_v05_noise.mp4
python stress_viz/animate_3d.py --frame 200 --out still.png      # single still for the report

python stress_viz/make_video.py --group "Group N" --members "Name (NIM), ..."
```
Each animation takes ~1.5 min to render (400 frames, 1280×720, 20 fps, real time).

## Stress-test definitions
- **Current sweep:** constant current, magnitude rescaled after `reset` to exactly 0, 0.1, …, 0.6 m/s
  (random direction from the env's RNG). Training/design range is ≤ 0.3 m/s. Drag ±20 %, added mass ±10 %.
- **Noise sweep:** Gaussian noise on the 13-D observation: σ = σ_p (position error, m), σ_p/2 (u,v,w and p,q,r),
  σ_p/4 (quaternion components, re-normalised). Current fixed at 0.2 m/s. Noise reaches the SMC's DOB and the
  SAC integral states as well.
- Controllers: `smc_dob` (4-DOF), `smc_dob_6dof`, SAC `s0_const`, `s1_const`, `s2_const` (pooled in plots).
- Success = not terminated and, at the end, ‖e_pos‖ < 0.2 m and attitude error < 0.2 rad (same as `evaluate.py`).
  Tilt = angle between body z-axis and vertical. Chattering = mean |ΔV| of the 8 thruster commands per step.

## Main results (20 seeds; SAC = 3 training seeds pooled, 60 episodes)
| Current [m/s] | SAC ss-err [cm] | SAC success | SMC 4-DOF tilt [°] | SMC 4-DOF success | SMC 6-DOF ss-err [cm] | SMC 6-DOF success |
|---|---|---|---|---|---|---|
| 0.0 | 7.0 | 98 % | 0.8 | 100 % | 0.00 | 100 % |
| 0.2 | 10.2 | 70 % | 4.3 | 100 % | 0.00 | 100 % |
| 0.3 | 17.6 | 37 % | 17.9 | 20 % | 0.00 | 100 % |
| 0.4 | 27.2 | 18 % | 43.9 | 5 % | 0.00 | 100 % |
| 0.5 | 59.4 | 2 % | 59.1 | 5 % | 0.02 | 100 % |
| 0.6 | 105.8 | 0 % | 68.4 | 5 % | 1.65 | 95 % |

| σ_p [cm] | SMC ss-err [cm] | SMC chattering | SAC ss-err [cm] | SAC chattering | SAC thrust [N] |
|---|---|---|---|---|---|
| 0 | 0.00 | 0.0015 | 10.2 | 0.19 | 45 |
| 1 | 0.26 | 0.048 | 9.9 | 0.51 | 78 |
| 4 | 1.06 | 0.164 | 8.8 | 0.73 | 133 |

Note: SAC's success at a *fixed* 0.3 m/s (37 %) is lower than in S2 of `evaluate.py` (92 %) because S2 draws the
speed uniformly in [0, 0.3] m/s (mean 0.15 m/s).

Full tables: `stress_results/summary_current.csv`, `summary_noise.csv`; per-episode: `sweep_*.csv`.
Figures: `stress_results/fig_stress_current.png`, `fig_stress_noise.png`.
