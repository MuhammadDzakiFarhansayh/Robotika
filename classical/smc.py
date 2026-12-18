"""Kontroler klasik: Sliding Mode Control (SMC) + Nonlinear Disturbance Observer (NDO).

Bagian Orang 2. Memakai simulator `auv-sim` (Orang 1) TANPA mengubah kodenya.

Model nominal (Fossen), d = gangguan gabungan (arus laut + salah model + efek thruster):
    M nu_dot + C(nu) nu + D(nu) nu + g(q) = tau + d

1) Sliding variable (gaya Slotine-Li), semua di frame BODY:
       e_p   = R^T (p - p_d)                       error posisi            [m]
       e_a   = 2 * eps                              eps = bagian vektor kuaternion error (~ sudut) [rad]
       nu_r  = [R^T p_d_dot - Lam_p e_p ;  w_d - Lam_a e_a]      kecepatan referensi
       s     = nu - nu_r
   Jika s = 0 maka e_dot = -Lam e  ->  error turun eksponensial ke nol.

2) Hukum kontrol:
       tau = M nu_r_dot + C(nu) nu_r + D(nu) nu_r + g(q)   (bagian "equivalent", model nominal)
             - d_hat                                       (kompensasi gangguan dari NDO)
             - K_d s                                       (redaman)
             - K_s sat(s / Phi)                            (switching; sat = sign yang dihaluskan)

3) Nonlinear Disturbance Observer (Chen et al.), tidak butuh nu_dot:
       d_hat = z + L M nu
       z_dot = -L z - L (L M nu + tau_app - n(nu, q)),   n = C(nu) nu + D(nu) nu + g(q)
   Dinamika error: e_d_dot = -L e_d + d_dot   ->  d_hat -> d bila arus konstan.
   tau_app = wrench yang BENAR-BENAR keluar dari thruster, diprediksi dengan model thruster
   nominal (kurva F(V) + lag K(s) dari datasheet) -> observer tidak "windup" saat saturasi.

Observasi yang dipakai hanya observasi AUVEnv (13) + referensi yang direncanakan (env.reference).
Arus laut, drag acak, dan `info` TIDAK dipakai kontroler.
"""
from dataclasses import dataclass, asdict, replace
import time

import numpy as np
import gymnasium as gym

from _paths import ensure_auv_sim  # noqa: F401
from auv_sim import AUVEnv, EnvConfig, BlueROV2Params, AUVDynamics, ThrusterModel
from auv_sim.quat import quat_to_rot, quat_from_euler, quat_mul, skew


@dataclass
class SMCParams:
    """Parameter desain. Urutan DOF: [surge X, sway Y, heave Z, roll K, pitch M, yaw N]."""
    dofs: tuple = (0, 1, 2, 5)          # DOF yang dikendalikan (sama dengan SAC); roll/pitch stabil pasif
    lam: tuple = (0.6, 0.6, 0.6, 1.0, 1.0, 1.0)          # Lambda [1/s]: kecepatan error -> 0
    k_d: tuple = (40.0, 40.0, 60.0, 1.0, 1.0, 1.5)       # K_d [N/(m/s)], [Nm/(rad/s)]
    k_s: tuple = (5.0, 5.0, 5.0, 0.3, 0.3, 0.5)          # K_s [N], [Nm]  (kecil karena ada DOB)
    phi: tuple = (0.05, 0.05, 0.05, 0.1, 0.1, 0.1)       # Phi boundary layer [m/s], [rad/s]
    use_dob: bool = True
    L: tuple = (3.0, 3.0, 3.0, 3.0, 3.0, 3.0)            # gain observer [1/s] (bandwidth NDO)
    use_thruster_model: bool = True     # prediksi gaya aktual (lag K(s)) untuk NDO
    feedforward: bool = True            # pakai turunan referensi (penting untuk path following)


# Varian siap pakai untuk ablation / laporan
PRESETS = {
    # SMC + DOB (rekomendasi)
    "smc_dob": SMCParams(),
    # SMC dengan boundary layer, TANPA DOB: K_s harus besar untuk menutupi arus (~20 N)
    "smc_bl": SMCParams(use_dob=False, k_s=(25.0, 25.0, 25.0, 0.5, 0.5, 1.5)),
    # SMC "murni" (Phi sangat kecil ~ fungsi sign), TANPA DOB: contoh chattering
    "smc_sign": SMCParams(use_dob=False, k_s=(25.0, 25.0, 25.0, 0.5, 0.5, 1.5),
                          phi=(1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3)),
    # SMC + DOB di 6 DOF penuh (roll & pitch ikut dikendalikan -> tidak miring karena arus samping)
    "smc_dob_6dof": SMCParams(dofs=(0, 1, 2, 3, 4, 5)),
}


def sat(x):
    return np.clip(x, -1.0, 1.0)


class SMCController:
    """Pemakaian (sama polanya dengan SACController milik Orang 3):

        ctrl = SMCController("smc_dob")                      # atau SMCController(SMCParams(...))
        env = ctrl.make_env(dict(current_mode="constant"))   # AUVEnv + hook (reset otomatis)
        obs, info = env.reset(seed=123)
        while True:
            obs, r, term, trunc, info = env.step(ctrl.act(obs))
            if term or trunc: break

    act(obs) mengembalikan perintah 8 thruster di [-1, 1] (aksi asli AUVEnv).
    info tambahan: tau_cmd, d_hat, s, alloc_saturated.
    """

    def __init__(self, params="smc_dob", model_params=None):
        self.p = PRESETS[params] if isinstance(params, str) else params
        self.name = params if isinstance(params, str) else "custom"
        mp = model_params or BlueROV2Params()          # model NOMINAL (tanpa drag acak)
        self.model = AUVDynamics(mp)
        self.thr = ThrusterModel(mp)
        self.M = self.model.M
        self.mask = np.zeros(6)
        self.mask[list(self.p.dofs)] = 1.0
        self.env = None
        self.reset()

    # ------------------------------------------------------------------ setup
    def make_env(self, env_kwargs=None):
        env = _SMCHook(AUVEnv(EnvConfig(**(env_kwargs or {}))), self)
        self.bind(env)
        return env

    def bind(self, env):
        self.env = env
        return self

    def reset(self):
        self.z = None
        self.nu_prev = None
        self.tau_app_prev = np.zeros(6)
        self.thr.reset()
        self.last = {}
        self.compute_time = []

    # ------------------------------------------------------------------ model helpers
    def _n(self, nu, R):
        """n(nu,q) = C(nu) nu + D(nu) nu + g(q) dari model nominal."""
        C = self.model._coriolis(self.M, nu)
        D = self.model.d_lin + self.model.d_quad * np.abs(nu)
        return C @ nu + D * nu + self.model._restoring(R)

    def _reference(self, t, h=1e-3):
        """p_d, p_d_dot, p_d_ddot (NED) dan psi_d, psi_d_dot, psi_d_ddot dari rencana referensi."""
        base = self.env.unwrapped
        p0, y0 = base.reference(t)
        if not self.p.feedforward:
            return np.asarray(p0), np.zeros(3), np.zeros(3), y0, 0.0, 0.0
        pp, yp = base.reference(t + h)
        pm, ym = base.reference(max(t - h, 0.0))
        hm = h if t >= h else t
        p0, pp, pm = map(np.asarray, (p0, pp, pm))
        if hm == 0:                                 # t = 0: beda maju
            p2, y2 = base.reference(2 * h)
            pd = (pp - p0) / h
            pdd = (np.asarray(p2) - 2 * pp + p0) / h**2
            yd, ydd = (yp - y0) / h, (y2 - 2 * yp + y0) / h**2
        else:
            pd = (pp - pm) / (2 * h)
            pdd = (pp - 2 * p0 + pm) / h**2
            yd, ydd = (yp - ym) / (2 * h), (yp - 2 * y0 + ym) / h**2
        return p0, pd, pdd, y0, yd, ydd

    # ------------------------------------------------------------------ main law
    def act(self, obs):
        t0 = time.perf_counter()
        p, base = self.p, self.env.unwrapped
        dt = base.ep.dt
        obs = np.asarray(obs, dtype=float)
        e_p = -obs[0:3]                         # obs = R^T (p_d - p)  ->  e_p = R^T (p - p_d)
        q_err = obs[3:7]                        # q_ref^-1 (x) q, w >= 0
        eta, eps = q_err[0], q_err[1:4]
        e_a = 2.0 * eps
        nu = obs[7:13]
        v, w = nu[:3], nu[3:]

        # Rotasi kendaraan dari referensi yaw + kuaternion error (tanpa membaca state simulator)
        _, pd, pdd, psi_d, psid, psidd = self._reference(base.t)
        q = quat_mul(quat_from_euler(0.0, 0.0, psi_d), q_err)
        R = quat_to_rot(q)

        lam = np.asarray(p.lam)
        lam_p, lam_a = lam[:3], lam[3:]
        # Kecepatan referensi nu_r
        v_d = R.T @ pd                                   # kecepatan referensi di body
        w_d = R.T @ np.array([0.0, 0.0, psid])
        v_r = v_d - lam_p * e_p
        w_r = w_d - lam_a * e_a
        nu_r = np.concatenate([v_r, w_r])
        s = nu - nu_r
        # Turunan nu_r (analitik): e_p_dot = v - v_d - w x e_p ;  e_a_dot = (eta I + S(eps)) (w - w_d)
        e_p_dot = v - v_d - np.cross(w, e_p)
        e_a_dot = (eta * np.eye(3) + skew(eps)) @ (w - w_d)
        v_d_dot = -np.cross(w, v_d) + R.T @ pdd
        w_d_dot = -np.cross(w, w_d) + R.T @ np.array([0.0, 0.0, psidd])
        nu_r_dot = np.concatenate([v_d_dot - lam_p * e_p_dot, w_d_dot - lam_a * e_a_dot])

        # Disturbance observer
        d_hat = np.zeros(6)
        L = np.asarray(p.L)
        if p.use_dob:
            if self.z is None:                           # inisialisasi: d_hat(0) = 0
                self.z = -L * (self.M @ nu)
            else:
                n_prev = self._n(self.nu_prev, self.R_prev)
                z_dot = -L * (self.z + L * (self.M @ self.nu_prev)) - L * (self.tau_app_prev - n_prev)
                self.z = self.z + dt * z_dot
            d_hat = self.z + L * (self.M @ nu)

        # Hukum kontrol SMC
        C = self.model._coriolis(self.M, nu)
        D = self.model.d_lin + self.model.d_quad * np.abs(nu)
        tau_eq = self.M @ nu_r_dot + C @ nu_r + D * nu_r + self.model._restoring(R)
        tau = (tau_eq - d_hat - np.asarray(p.k_d) * s
               - np.asarray(p.k_s) * sat(s / np.asarray(p.phi)))
        tau = tau * self.mask                             # DOF tak dikendalikan -> 0

        cmd, saturated = base.thr.allocate(tau)

        # Prediksi wrench yang benar-benar keluar (untuk NDO di langkah berikutnya)
        if p.use_thruster_model:
            f = self.thr.step(cmd, dt)
        else:
            f = self.thr.cmd_to_force(cmd)
        self.tau_app_prev = self.thr.wrench(f)
        self.nu_prev, self.R_prev = nu.copy(), R

        self.last = dict(tau_cmd=tau, d_hat=d_hat * self.mask, s=s, alloc_saturated=saturated,
                         tau_app=self.tau_app_prev.copy())
        self.compute_time.append(time.perf_counter() - t0)
        return cmd


class _SMCHook(gym.Wrapper):
    """Wrapper tipis: reset kontroler saat env di-reset dan menambah log kontroler ke info."""

    def __init__(self, env, ctrl):
        super().__init__(env)
        self.ctrl = ctrl

    def reset(self, **kwargs):
        self.ctrl.reset()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        info.update(self.ctrl.last)
        return obs, r, term, trunc, info


def params_to_dict(p):
    return asdict(p)


__all__ = ["SMCParams", "SMCController", "PRESETS", "params_to_dict", "replace"]
