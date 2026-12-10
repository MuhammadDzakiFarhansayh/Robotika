# auv-sim: simulator 6-DOF BlueROV2 (8 thruster) di arus laut

Environment Gymnasium untuk Topik 3 (AUV station-keeping & path following).
Model: Fossen (2021), kuaternion, arus laut irrotasional, ketidakpastian drag, batas & lag thruster.

> Parameter di `auv_sim/params.py` diambil dari von Benzon et al. (JMSE 2022), Tabel A1 + Pers. (18)-(19).
> Lihat bagian "Sumber parameter" di bawah, ada 3 hal yang perlu dicek ulang ke PDF.

## Instalasi & tes
```bash
pip install -r requirements.txt
python -m pytest -q
```

## Interface (kontrak dengan tim)

**Observasi** (13, float32, arus TIDAK terlihat):

| idx | isi | satuan |
|---|---|---|
| 0:3 | error posisi (referensi − kendaraan) di frame **body** | m |
| 3:7 | kuaternion error `q_ref⁻¹ ⊗ q`, `[w,x,y,z]`, `w ≥ 0` (sejajar = `[1,0,0,0]`) | - |
| 7:10 | kecepatan linear `u,v,w` (body) | m/s |
| 10:13 | kecepatan sudut `p,q,r` (body) | rad/s |

**Aksi** (8): tegangan thruster ternormalisasi `V_i ∈ [-1, 1]` (urutan T1..T8 seperti paper).
Gaya = polinomial F(V) (maks ≈ 30,4 N per thruster, Pers. 18) lalu lag orde-3 K(s) (Pers. 19).
T1-T4 horizontal, T5-T8 vertikal (aksi positif = dorong ke ATAS). Posisi/arah ada di `params.py`.
Mode horizontal: surge = (+,+,−,−), sway = (−,+,−,+), yaw = (−,+,+,−) pada T1..T4.

**Konvensi:** SI, sudut rad, frame NED (z ke bawah), kuaternion `[w,x,y,z]` body→NED,
state internal `[pos(3), quat(4), nu(6)]`.

**Konfigurasi** (`EnvConfig`, atau override per episode lewat `env.reset(options={...})`):
`scenario` (`station_keeping` | `path_following`), `path` (`line` | `circle`),
`current_mode` (`none` | `constant` | `time_varying`), `current_speed_max`,
`drag_uncertainty`, `added_mass_uncertainty`, `dt`, `max_steps`, `target_pos`, `target_yaw`, dll.

**`info`** (hanya untuk analisis, jangan dimasukkan ke kontroler): `current_ned`, `thruster_force`,
`saturated`, `e_pos_norm`, `e_ang`, `success`, `state`, `drag_scale`.

**Reward:** `default_reward` di `auv_sim/env.py` (error posisi/sikap, kecepatan, energi, kehalusan aksi,
bonus dalam toleransi, penalti keluar batas). Override: `AUVEnv(reward_fn=fungsi_kamu)`; bobot di
`EnvConfig.reward_weights`.

**Terminasi:** error posisi > `max_dist` atau kendaraan di atas permukaan (z < 0). Truncation di `max_steps`.

## Pemakaian

Kontroler klasik (SMC) memberi wrench 6-DOF; ubah ke aksi 8 thruster dengan helper:
```python
from auv_sim import AUVEnv
env = AUVEnv()
obs, info = env.reset(seed=0)
action, saturated = env.thr.allocate(tau_desired)   # tau_desired: [Fx,Fy,Fz,Mx,My,Mz] (N, Nm)
obs, r, terminated, truncated, info = env.step(action)
```
DRL (Stable-Baselines3):
```python
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
venv = VecNormalize(DummyVecEnv([lambda: AUVEnv()]))
SAC("MlpPolicy", venv, verbose=1).learn(500_000)
```

## Sumber parameter (von Benzon et al., 2022)
| Parameter | Nilai | Sumber |
|---|---|---|
| m, ∇, g, ρ | 13,5 kg; 0,0134 m³; 9,82; 1000 | Tabel A1 |
| Ix, Iy, Iz | 0,26; 0,23; 0,37 kg·m² | Tabel A1 |
| CG, CB | (0,0,0); (0,0,−0,01) m | Tabel A1 |
| Added mass | 6,36; 7,12; 18,68; 0,189; 0,135; 0,222 | Tabel A1 |
| Damping linear | 13,7; 0; 33,0; 0; 0,8; 0 | Tabel A1 |
| Damping kuadratik | 141; 217; 190; 1,19; 0,47; 1,5 | Tabel A1 |
| Thruster | F(V) polinomial orde 9, K(s) orde 3 | Pers. 18, 19 |

Validasi: `tests/test_sanity.py` mengecek gaya maks (85/85/120 N) dan kecepatan maks
(0,72/0,63/0,71 m/s) terhadap Tabel 4 paper.

**Cek ulang ke PDF (Tabel A1):**
1. `β₃` (arah thruster 3): hasil ekstraksi teks PDF terbaca `3π/4`, yang tidak menghasilkan vektor 45°.
   Dipakai `3π/2` (membuat mode surge/sway/yaw saling ortogonal). Periksa tabel aslinya.
2. Nilai added mass dan damping di Tabel A1 tertulis positif; diperlakukan sebagai magnitudo.
3. Tether (τ_tet) **tidak** dimodelkan (asumsi AUV tanpa kabel), tulis ini sebagai asumsi di laporan.

Opsi `EnvConfig(dynamics_formulation="benzon")` memakai Pers. (23) paper persis
(`Mν̇ + C(ν)ν + D(ν_r)ν_r + g = τ`); default `"relative"` memakai bentuk Fossen dengan ν_r.

## Catatan model
- Arus: `nu_r = nu - nu_c`, arus konstan di NED (Fossen 2021); `time_varying` = proses Ornstein-Uhlenbeck.
- Kesetimbangan surge lurus **tidak stabil** (Munk moment, redaman yaw kecil): ini fisik, kontroler yang menstabilkan.
- Kecepatan: ±1.300 langkah/detik per environment (1 inti CPU); gunakan beberapa env paralel untuk DRL.
