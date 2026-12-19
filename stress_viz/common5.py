"""Shared helpers for Person 5 (stress test + 3D visualisation).

Builds the SAME environment/controller pipeline as evaluate.py, plus two stress knobs that the
simulator itself does not expose (the simulator code is NOT modified):

  * fixed current speed  : after reset, the random current vector is rescaled to an exact magnitude
                           (random heading/vertical part kept), so speed can be swept beyond the
                           training range (training/design range: <= 0.3 m/s).
  * sensor noise         : zero-mean Gaussian noise added to the 13-D observation that BOTH controllers
                           see (position error, error quaternion, body velocities). The noise is injected
                           below the controller wrappers, so SMC's DOB and SAC's integral states also see it.
                           All metrics are computed from the TRUE state in `info`.
"""
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "auv-sim" / "auv-sim", ROOT / "classical", ROOT / "drl"):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import torch  # noqa: E402

_orig_load = torch.load


def _safe_load(f, *a, **k):  # same workaround as evaluate.py (SB3 zip loading on some torch versions)
    if isinstance(f, zipfile.ZipExtFile):
        f = io.BytesIO(f.read())
    return _orig_load(f, *a, **k)


torch.load = _safe_load
torch.set_num_threads(1)

from auv_sim import AUVEnv, EnvConfig  # noqa: E402
from auv_sim.quat import quat_to_euler, quat_normalize, quat_to_rot  # noqa: E402
from smc import SMCController, _SMCHook  # noqa: E402
from common import SACController  # noqa: E402
from wrappers import WrenchIntegralWrapper  # noqa: E402

DRL_RUNS = ROOT / "drl" / "runs"


# ------------------------------------------------------------------------- stress wrappers
class StressWrapper(gym.Wrapper):
    """Fixed current magnitude + Gaussian observation noise. Sits directly on AUVEnv."""

    def __init__(self, env, current_speed=None, noise=0.0, noise_seed=None):
        super().__init__(env)
        self.current_speed = current_speed
        self.noise = float(noise)
        self.rng = np.random.default_rng(noise_seed)
        # sigma per observation block, scaled by `noise` (level 1.0 = 1 m, 1 m/s, 1 rad/s)
        self.sig = np.concatenate([np.full(3, 1.0),      # position error [m]
                                   np.full(4, 0.25),     # quaternion components (~0.5 rad per unit)
                                   np.full(3, 0.5),      # u, v, w [m/s]
                                   np.full(3, 0.5)])     # p, q, r [rad/s]

    def _noisy(self, obs):
        if self.noise <= 0:
            return obs
        o = obs.astype(float) + self.noise * self.sig * self.rng.standard_normal(13)
        q = quat_normalize(o[3:7])
        o[3:7] = q if q[0] >= 0 else -q
        return o.astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        base = self.env.unwrapped
        if self.current_speed is not None:
            cur = base.current
            v = cur.v_mean.copy()
            n = np.linalg.norm(v)
            if n < 1e-9:   # mode 'none' -> pick a random horizontal heading
                th = self.rng.uniform(-np.pi, np.pi)
                v, n = np.array([np.cos(th), np.sin(th), 0.0]), 1.0
            cur.v_mean = v / n * self.current_speed
            cur.v = cur.v_mean.copy()
            base.v_c = cur.v.copy()
            info["current_ned"] = cur.v.copy()
        return self._noisy(obs), info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        return self._noisy(obs), r, term, trunc, info


# ------------------------------------------------------------------------- controllers
CONTROLLERS = {
    "SMC+DOB (4-DOF)": ("smc", "smc_dob"),
    "SMC+DOB (6-DOF)": ("smc", "smc_dob_6dof"),
    "SAC s0": ("sac", "s0_const"),
    "SAC s1": ("sac", "s1_const"),
    "SAC s2": ("sac", "s2_const"),
}
_SAC_CACHE = {}


def make_pair(kind, key, env_kwargs, current_speed=None, noise=0.0, noise_seed=None):
    """Return (controller, env) with the stress wrapper inserted under the controller wrapper."""
    if kind == "smc":
        ctrl = SMCController(key)
        base = AUVEnv(EnvConfig(**env_kwargs))
        env = _SMCHook(StressWrapper(base, current_speed, noise, noise_seed), ctrl)
        ctrl.bind(env)
        return ctrl, env
    if key not in _SAC_CACHE:
        _SAC_CACHE[key] = SACController(DRL_RUNS / key)
    ctrl = _SAC_CACHE[key]
    kw = dict(ctrl.meta["env_kwargs"])
    kw.update(env_kwargs)
    base = AUVEnv(EnvConfig(**kw))
    env = WrenchIntegralWrapper(StressWrapper(base, current_speed, noise, noise_seed),
                                **ctrl.meta["wrapper_kwargs"])
    return ctrl, env


def tilt_deg(qs):
    """Tilt = angle between body z-axis and the vertical (independent of yaw) [deg]."""
    return np.degrees(np.array([np.arccos(np.clip(quat_to_rot(q)[2, 2], -1, 1)) for q in qs]))


def rollout(ctrl, env, seed, log=False):
    """Run one episode; metrics from TRUE state. Returns (metrics, trajectory-or-None)."""
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    p_ref, yaw_ref = base.reference(0.0)
    T = dict(t=[], pos=[], q=[], eul=[], e=[], ea=[], f=[], cur=[], cmd=[])
    times = []
    term = False
    while True:
        t0 = time.perf_counter()
        a = ctrl.act(obs)
        times.append(time.perf_counter() - t0)
        obs, _, term, trunc, info = env.step(a)
        cmd = np.asarray(a, float) if len(a) == 8 else base.thr.allocate(info["tau_cmd"])[0]
        st = info["state"]
        T["t"].append(info["t"]); T["pos"].append(st[:3].copy()); T["q"].append(st[3:7].copy())
        T["eul"].append(quat_to_euler(st[3:7])); T["e"].append(info["e_pos_norm"]); T["ea"].append(info["e_ang"])
        T["f"].append(info["thruster_force"].copy()); T["cur"].append(info["current_ned"].copy())
        T["cmd"].append(cmd)
        if term or trunc:
            break
    T = {k: np.asarray(v) for k, v in T.items()}
    T["p_ref"], T["yaw_ref"], T["failed"] = np.asarray(p_ref), yaw_ref, bool(term)
    n = len(T["t"])
    tail = slice(int(0.75 * n), n)
    T["tilt"] = tilt = tilt_deg(T["q"])
    m = dict(seed=seed, failed=int(term),
             rmse_pos=float(np.sqrt(np.mean(T["e"] ** 2))),
             ss_pos=float(np.mean(T["e"][tail])),
             max_tilt_deg=float(tilt.max()),
             ss_tilt_deg=float(np.mean(tilt[tail])),
             chatter=float(np.mean(np.abs(np.diff(T["cmd"], axis=0)))) if n > 1 else 0.0,
             thrust=float(np.mean(np.sum(np.abs(T["f"]), axis=1))),
             success=int((not term) and T["e"][-1] < 0.2 and T["ea"][-1] < 0.2),
             t_us=float(np.mean(times) * 1e6))
    return m, (T if log else None)
