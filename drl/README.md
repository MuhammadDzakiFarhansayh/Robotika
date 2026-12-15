# drl: kontroler Deep RL (SAC) untuk station-keeping BlueROV2

Bagian Orang 3. Memakai simulator `auv-sim` (Orang 1) **tanpa mengubah kodenya**.

## Isi
| File | Fungsi |
|---|---|
| `wrappers.py` | `WrenchIntegralWrapper`: aksi wrench + observasi tambahan (integral error, aksi sebelumnya) |
| `common.py` | `make_env()`, kurikulum arus `STAGES`, `SACController` (muat model untuk evaluasi) |
| `train_sac.py` | script training SAC (Stable-Baselines3) |
| `_paths.py` | supaya `import auv_sim` jalan tanpa instalasi (cari folder `auv-sim` di sebelah `drl`) |

## Instalasi
```bash
pip install -r requirements.txt        # numpy, gymnasium, torch, stable-baselines3, tensorboard
```

## Desain (untuk bagian Solution Modelling)
**Aksi** (default 4): wrench ternormalisasi `[X, Y, Z, N]` (surge, sway, heave, yaw) di `[-1, 1]`,
diskalakan ke batas teoritis per DOF (`|T| f_max` ≈ 86,6 N; 86,6 N; 122,5 N; 23,1 Nm), lalu
dialokasikan ke 8 thruster lewat `env.thr.allocate()` (pseudo-inverse) — **jalur yang sama dengan SMC**.
Roll dan pitch diberi wrench 0 (BlueROV2 stabil pasif karena CB di atas CG). Untuk 6-DOF: `--dofs 0,1,2,3,4,5`.

**Observasi** (23 untuk 4 DOF):
| idx | isi |
|---|---|
| 0:13 | observasi asli AUVEnv (error posisi body, kuaternion error, kecepatan) |
| 13:16 | integral error posisi (integrasi di NED, ditampilkan di body), dibatasi ±2 m·s, dinormalisasi |
| 16:19 | integral error sikap, dibatasi ±1 s, dinormalisasi |
| 19:23 | aksi sebelumnya |

Kenapa integral? Policy MLP tanpa memori berperilaku seperti kontroler P: untuk menahan arus konstan
ia butuh error tersisa (steady-state offset). Integral error memberi "aksi integral" seperti PI/DOB.
Ablation: `--no-integral`.

Kenapa aksi sebelumnya? Thruster punya lag orde-3 (K(s)); gaya aktual tidak ada di observasi.

**Reward**: `default_reward` dari `auv_sim/env.py` (milik Orang 1). **Arus tidak pernah masuk observasi.**

**Domain randomization** (sudah ada di `AUVEnv.reset`): arus (arah acak, kecepatan 0–0,3 m/s),
drag ±20% per DOF, added mass ±10%, posisi/sikap awal.

**Hyperparameter default**: SAC, MLP 256-256, lr 3e-4, batch 256, buffer 300k, γ = 0,99,
learning_starts 5000, VecNormalize (obs saja).

## Training (kurikulum)
```bash
# Tahap 1: tanpa arus
python train_sac.py --stage none --steps 200000 --seed 0 --out runs/s0_none
# Tahap 2: arus konstan acak, lanjut dari tahap 1
python train_sac.py --stage constant --steps 300000 --seed 0 --init-from runs/s0_none --out runs/s0_const
# (opsional) Tahap 3: arus berubah waktu
python train_sac.py --stage time_varying --steps 200000 --seed 0 --init-from runs/s0_const --out runs/s0_tv
```
Ulangi untuk `--seed 1`, `--seed 2`, ... (minimal 3 seed). Pantau: `tensorboard --logdir runs`.

Output tiap run: `best_model.zip` + `vecnormalize.pkl` (pasangan best), `final_model.zip` +
`vecnormalize_final.pkl`, `config.json` (konfigurasi + waktu training), `eval/evaluations.npz`, `checkpoints/`.

**Waktu (diukur di CPU cloud 2 core, 1 env):** ±60–100 step/detik termasuk evaluasi →
200k step ≈ 35–55 menit. Laptop/Colab bisa berbeda; angka aktual tercatat di `config.json`.

## Lihat robotnya bergerak
```bash
python lihat_policy.py --run runs/s0_none --current none          # model terbaik sejauh ini
python lihat_policy.py --run runs/s0_const --current constant --seed 5
python lihat_policy.py --random                                   # pembanding: aksi acak
python lihat_policy.py --run runs/s0_const --save demo.gif        # simpan jadi GIF
```
Kiri: lintasan 3D robot (merah = robot + arah hadap, hijau = target, biru = arah arus).
Kanan atas: error posisi vs waktu (garis putus = toleransi 0,2 m). Kanan bawah: gaya 8 thruster.
Bisa dijalankan saat training masih berjalan (memakai best_model.zip terakhir).

## Untuk evaluasi (Orang 4)
```python
from common import SACController
ctrl = SACController("runs/s0_const")                 # best_model.zip + vecnormalize.pkl
env = ctrl.make_env(dict(current_mode="constant"))    # wrapper sama persis dengan training
obs, info = env.reset(seed=123)                       # pakai seed yang sama dengan SMC
done = False
while not done:
    obs, r, term, trunc, info = env.step(ctrl.act(obs))
    done = term or trunc
```
`info` tetap berisi `e_pos_norm`, `e_ang`, `success`, `thruster_force`, plus `tau_cmd` dan `alloc_saturated`.
Waktu inference ±0,34 ms/langkah (CPU, diukur) — untuk analisis kompleksitas.

## Catatan untuk laporan
- "Dataset" RL = interaksi dengan simulator. Train: rentang arus/drag di `STAGES` + `--drag-unc`.
  Test: pakai skenario yang tidak dilihat saat training (mis. arus 0,4 m/s, drag ±30%).
- Simpan model akhir yang dipakai di laporan ke Git (pakai Git LFS bila perlu); folder `runs/` lain jangan di-commit.
