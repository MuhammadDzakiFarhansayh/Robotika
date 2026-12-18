# classical: Sliding Mode Control + Disturbance Observer (Orang 2)

Kontroler klasik untuk station-keeping BlueROV2. Memakai simulator `auv-sim` (Orang 1) **tanpa mengubah kodenya**,
dengan pola pemakaian yang sama seperti `SACController` (Orang 3).

## Isi
| File | Fungsi |
|---|---|
| `smc.py` | `SMCController` (SMC + Nonlinear Disturbance Observer), `SMCParams`, preset varian |
| `run_smc.py` | eksperimen multi-seed, ablation, sweep parameter, grafik → `results/` |
| `_paths.py` | supaya `import auv_sim` jalan tanpa instalasi |

## Instalasi & menjalankan
```bash
pip install -r ../auv-sim/auv-sim/requirements.txt matplotlib
python run_smc.py --quick              # cek cepat (±2 detik)
python run_smc.py --all --seeds 20     # semua eksperimen + grafik (±2 menit di CPU 2 core)
```

## Untuk evaluasi (Orang 4)
```python
from smc import SMCController
ctrl = SMCController("smc_dob_6dof")                 # atau "smc_dob" (4 DOF, sama dengan SAC)
env = ctrl.make_env(dict(current_mode="constant"))   # AUVEnv biasa + reset kontroler otomatis
obs, info = env.reset(seed=123)                      # seed sama dengan SAC
done = False
while not done:
    obs, r, term, trunc, info = env.step(ctrl.act(obs))   # act -> perintah 8 thruster [-1,1]
    done = term or trunc
```
`info` tambahan: `tau_cmd` (wrench yang diminta), `d_hat` (tebakan gangguan), `s` (sliding variable),
`alloc_saturated`. Waktu komputasi per langkah ada di `ctrl.compute_time` (±0,2 ms, Python).

## Penjelasan sederhana
Robot harus diam di titik target walaupun didorong arus yang tidak diketahui.

1. **Sliding surface (s).** Dari error posisi/arah, dihitung "kecepatan ideal" `ν_r = −Λ·error`
   (makin jauh, makin cepat kembali). `s = ν − ν_r` = seberapa jauh robot dari perilaku ideal itu.
   Kalau `s = 0`, error pasti turun eksponensial ke nol.
2. **SMC.** Gaya = (gaya yang dibutuhkan menurut model fisika) − `K_d·s` − `K_s·sat(s/Φ)`.
   Suku terakhir adalah "koreksi tegas" yang membuat robot kebal gangguan. `sat` adalah versi halus dari
   `sign` dengan lebar `Φ` (boundary layer) untuk mencegah chattering.
3. **Disturbance Observer.** Membandingkan gaya yang dikirim dengan gerakan yang terjadi:
   selisihnya = gangguan (arus + kesalahan model). Tebakan `d̂` langsung dikurangkan dari gaya.
   Karena gangguan besar sudah ditangani DOB, `K_s` cukup kecil → chattering hilang.

Persamaan lengkap ada di docstring `smc.py`.

## Varian (ablation)
| Preset | Isi |
|---|---|
| `smc_sign` | SMC "murni" (Φ ≈ 0, mirip fungsi sign), tanpa DOB, K_s besar |
| `smc_bl` | SMC + boundary layer, tanpa DOB, K_s besar |
| `smc_dob` | SMC + boundary layer + DOB, 4 DOF (X, Y, Z, yaw), sama dengan SAC |
| `smc_dob_6dof` | sama, tetapi roll & pitch ikut dikendalikan |

Parameter desain (`SMCParams`): Λ = 0,6 s⁻¹ (posisi) / 1,0 s⁻¹ (sudut); K_d = 40/40/60 N·s/m, 1,5 N·m·s (yaw);
K_s = 5 N (dengan DOB) atau 25 N (tanpa DOB); Φ = 0,05 m/s; L = 3 s⁻¹.

## Hasil (20 seed, 20 detik per episode, mean ± std)
Skenario: S1 tanpa arus · S2 arus konstan ≤0,3 m/s · S3 arus berubah waktu ≤0,3 m/s ·
S4 stress test (arus ≤0,45 m/s, drag ±40%, added mass ±20%, di luar rentang desain).

| Varian | Skenario | Error tunak [cm] | Miring roll/pitch [°] | Chattering | Gaya thruster [N] | Sukses |
|---|---|---|---|---|---|---|
| smc_sign | S2 | 4,34 ± 1,25 | 2,4 | 0,590 | 72,1 | 1,00 |
| smc_bl | S2 | 1,71 ± 1,39 | 2,5 | 0,0025 | 15,2 | 1,00 |
| smc_dob | S2 | **0,01 ± 0,01** | 2,5 | 0,0017 | 15,2 | 1,00 |
| smc_dob_6dof | S2 | **0,00 ± 0,00** | **0,0** | 0,0014 | 15,5 | 1,00 |
| smc_bl | S4 | 5,50 ± 7,69 | 17,9 | 0,0047 | 26,3 | 0,60 |
| smc_dob | S4 | 0,31 ± 0,26 | 17,9 | 0,0029 | 26,8 | 0,60 |
| smc_dob_6dof | S4 | **0,18 ± 0,11** | **0,07** | 0,0025 | 29,5 | **1,00** |

Tabel lengkap: `results/summary.csv`. Chattering = rata-rata |ΔV| perintah thruster per langkah.
"Sukses" = di akhir episode error posisi < 0,2 m **dan** error sikap < 0,2 rad.

**Temuan utama**
- DOB menurunkan error tunak dari ±2 cm menjadi <0,5 mm tanpa menambah chattering.
- SMC tanpa boundary layer (sign) bergetar keras: gaya rata-rata thruster ±5× lebih besar (boros energi).
- Trade-off Φ (`fig_phi_tradeoff.png`): tanpa DOB, Φ kecil → chattering (lag thruster membuat siklus batas),
  Φ besar → error membesar; optimum ±0,05 m/s. Dengan DOB, error hampir nol untuk semua Φ ≥ 0,02.
- **Penting untuk seluruh tim:** jika hanya X, Y, Z, yaw yang dikendalikan (4 DOF, seperti SAC), robot bisa
  miring hingga ±65° saat transien dan ±18° di stress test (thruster horizontal di bawah CG, dan gaya
  pemulih roll/pitch BlueROV2 sangat kecil: CB hanya 1 cm di atas CG). Kegagalan di kolom "Sukses" berasal
  dari kemiringan ini, bukan dari posisi. Mengendalikan 6 DOF menghilangkannya.

## Grafik (`results/`)
| File | Isi |
|---|---|
| `fig_error.png` | error posisi (log) dan kemiringan roll/pitch, keempat varian |
| `fig_chattering.png` | perintah thruster: SMC sign vs SMC + DOB |
| `fig_dob.png` | tebakan DOB vs gangguan sebenarnya (arus berubah waktu) |
| `fig_phi_tradeoff.png` | akurasi vs chattering terhadap Φ |

## Catatan untuk laporan
- Kontroler hanya memakai observasi AUVEnv + rencana referensi. Arus, drag acak, dan `info` tidak dipakai.
- Model untuk kontroler = model **nominal** BlueROV2 (`params.py`); plant memakai drag/added mass acak.
- DOB memakai gaya thruster yang diprediksi dari model thruster nominal (kurva F(V) + lag K(s)), sehingga
  observer tidak "windup" saat thruster saturasi.
- `sweep_L.csv`: gain observer L lebih besar → error lebih kecil (0,96 cm di L = 0,3 menjadi 0,03 cm di L = 19),
  tetapi lebih sensitif terhadap noise sensor (simulator belum menambahkan noise; bisa jadi future work).
