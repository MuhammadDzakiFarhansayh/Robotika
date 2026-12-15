"""Wrapper Gymnasium untuk kontroler DRL (SAC) di atas auv_sim.AUVEnv.

Tidak mengubah kode simulator. Wrapper ini:
  1. Aksi = wrench ternormalisasi a in [-1,1]^n_dof, diskalakan ke gaya/momen [N, Nm],
     lalu dialokasikan ke 8 thruster dengan env.thr.allocate() -- jalur yang SAMA dengan SMC.
  2. Observasi ditambah:
       - integral error posisi (dihitung di NED, ditampilkan di frame body), dibatasi (anti-windup)
       - integral error sikap (vektor kuaternion error), dibatasi
       - aksi sebelumnya (karena thruster punya lag orde-3 yang tidak terlihat di observasi)
     Integral memberi policy "aksi integral" untuk menghilangkan steady-state offset akibat arus.

Observasi akhir (13 + 3 + 3 + n_dof):
    [0:13]   observasi asli AUVEnv (error posisi body, kuaternion error, nu)
    [13:16]  integral error posisi (body)          [m s]  -- skala oleh i_pos_max
    [16:19]  integral error sikap (q_err[1:4])     [s]    -- skala oleh i_att_max
    [19: ]   aksi sebelumnya (wrench ternormalisasi)
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from _paths import ensure_auv_sim  # noqa: F401  (menambahkan auv_sim ke sys.path)
from auv_sim.quat import quat_to_rot

DOF_NAMES = ("X", "Y", "Z", "K", "M", "N")


def wrench_limits(thruster_model):
    """Wrench maksimum per DOF (6,) bila semua thruster ikut membantu: |T| @ f_max."""
    return np.abs(thruster_model.T) @ np.full(thruster_model.n, thruster_model.f_max)


class WrenchIntegralWrapper(gym.Wrapper):
    def __init__(self, env, dofs=(0, 1, 2, 5), wrench_frac=1.0,
                 i_pos_max=2.0, i_att_max=1.0, use_integral=True, use_prev_action=True):
        """
        dofs        : indeks DOF wrench yang dikendalikan policy (default X,Y,Z,N = surge, sway, heave, yaw).
                      DOF lain (roll, pitch) diberi wrench 0 -> BlueROV2 stabil pasif di roll/pitch
                      karena CB di atas CG. Pakai dofs=(0,1,2,3,4,5) untuk 6-DOF penuh.
        wrench_frac : skala aksi -> wrench (1.0 = batas teoritis |T| f_max per DOF).
        i_pos_max   : batas integral error posisi [m s] (anti-windup).
        i_att_max   : batas integral error sikap [s].
        use_integral, use_prev_action : untuk ablation (bandingkan dengan/ tanpa).
        """
        super().__init__(env)
        self.base = env.unwrapped
        self.dofs = np.asarray(dofs, dtype=int)
        self.tau_scale = wrench_frac * wrench_limits(self.base.thr)[self.dofs]
        self.i_pos_max, self.i_att_max = float(i_pos_max), float(i_att_max)
        self.use_integral, self.use_prev_action = use_integral, use_prev_action
        n = len(self.dofs)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        n_obs = 13 + (6 if use_integral else 0) + (n if use_prev_action else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self._reset_memory()

    # ------------------------------------------------------------------------------
    def _reset_memory(self):
        self.i_pos_ned = np.zeros(3)
        self.i_att = np.zeros(3)
        self.prev_a = np.zeros(len(self.dofs))

    def action_to_wrench(self, a):
        """Aksi ternormalisasi (n,) -> wrench 6-DOF [N, Nm]."""
        tau = np.zeros(6)
        tau[self.dofs] = np.clip(np.asarray(a, float), -1.0, 1.0) * self.tau_scale
        return tau

    def _augment(self, obs):
        parts = [obs]
        if self.use_integral:
            R = quat_to_rot(self.base.x[3:7])
            i_pos_b = R.T @ self.i_pos_ned
            parts += [i_pos_b / self.i_pos_max, self.i_att / self.i_att_max]
        if self.use_prev_action:
            parts.append(self.prev_a)
        return np.concatenate(parts).astype(np.float32)

    def _integrate(self, obs):
        dt = self.base.ep.dt
        R = quat_to_rot(self.base.x[3:7])
        e_pos_ned = R @ obs[0:3].astype(float)                 # error posisi body -> NED
        self.i_pos_ned = self.i_pos_ned + dt * e_pos_ned
        n = np.linalg.norm(self.i_pos_ned)
        if n > self.i_pos_max:                                  # anti-windup: batasi magnitudo
            self.i_pos_ned *= self.i_pos_max / n
        self.i_att = np.clip(self.i_att + dt * obs[4:7].astype(float), -self.i_att_max, self.i_att_max)

    # ------------------------------------------------------------------------------
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._reset_memory()
        return self._augment(obs), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        tau = self.action_to_wrench(a)
        thr_cmd, saturated = self.base.thr.allocate(tau)
        obs, reward, terminated, truncated, info = self.env.step(thr_cmd)
        info["tau_cmd"] = tau
        info["alloc_saturated"] = saturated
        self.prev_a = a
        if self.use_integral:
            self._integrate(obs)
        return self._augment(obs), reward, terminated, truncated, info
