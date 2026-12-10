"""Gymnasium environment: 6-DOF BlueROV2 (8 thrusters) in ocean current.

Observation (13, float32, no current information):
    [0:3]   position error of reference w.r.t. vehicle, in BODY frame   [m]
    [3:7]   error quaternion q_ref^-1 (x) q, [w,x,y,z], w >= 0          (identity = aligned)
    [7:10]  body linear velocity  u, v, w                               [m/s]
    [10:13] body angular velocity p, q, r                               [rad/s]
Action (8): normalised thruster voltages V_i in [-1, 1] (see params.bluerov2_heavy_geometry);
force = F(V) polynomial followed by the 3rd-order thruster lag K(s) of von Benzon et al. (2022).
"""
from dataclasses import dataclass, field, replace
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .params import BlueROV2Params
from .dynamics import AUVDynamics
from .thrusters import ThrusterModel
from .current import OceanCurrent
from .quat import (quat_from_euler, quat_to_rot, quat_error, quat_angle)


def default_reward(ctx):
    """Default reward. ctx keys: e_pos_norm, e_ang, v_lin, v_ang, action, prev_action,
    out_of_bounds, tol_pos, tol_ang, w (weights dict). Override via AUVEnv(reward_fn=...)."""
    w = ctx["w"]
    r = (-w["pos"] * ctx["e_pos_norm"]
         - w["att"] * ctx["e_ang"]
         - w["vel"] * np.linalg.norm(ctx["v_lin"])
         - w["ang_vel"] * np.linalg.norm(ctx["v_ang"])
         - w["energy"] * float(np.mean(ctx["action"] ** 2))
         - w["smooth"] * float(np.mean((ctx["action"] - ctx["prev_action"]) ** 2)))
    if ctx["e_pos_norm"] < ctx["tol_pos"] and ctx["e_ang"] < ctx["tol_ang"]:
        r += w["bonus"]
    if ctx["out_of_bounds"]:
        r -= w["crash"]
    return float(r)


@dataclass
class EnvConfig:
    scenario: str = "station_keeping"      # 'station_keeping' | 'path_following'
    dt: float = 0.05                       # control period [s]
    substeps: int = 2                      # RK4 sub-steps per control period
    max_steps: int = 400
    # Disturbances
    current_mode: str = "constant"         # 'none' | 'constant' | 'time_varying'
    current_speed_max: float = 0.3         # [m/s]
    current_tau: float = 60.0
    current_sigma: float = 0.01
    drag_uncertainty: float = 0.2          # +-fraction on drag (per DOF, per episode)
    added_mass_uncertainty: float = 0.1
    # Reference
    target_pos: tuple = (0.0, 0.0, 5.0)    # NED [m] (z = depth); path start/centre for path following
    target_yaw: float = 0.0
    path: str = "line"                     # 'line' | 'circle'
    path_speed: float = 0.2                # [m/s]
    path_radius: float = 3.0               # [m] (circle)
    # Initial condition spread
    init_pos_range: float = 1.0
    init_yaw_range: float = 0.5
    init_att_range: float = 0.1            # roll/pitch [rad]
    dynamics_formulation: str = "relative"  # 'relative' | 'benzon' (see AUVDynamics); read at env creation
    # Termination
    max_dist: float = 8.0
    tol_pos: float = 0.2
    tol_ang: float = 0.2
    reward_weights: dict = field(default_factory=lambda: dict(
        pos=1.0, att=0.3, vel=0.1, ang_vel=0.05, energy=0.02, smooth=0.02, bonus=0.5, crash=50.0))


class AUVEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config=None, params=None, reward_fn=None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.params = params or BlueROV2Params()
        self.dyn = AUVDynamics(self.params, self.cfg.dynamics_formulation)
        self.thr = ThrusterModel(self.params)
        self.current = OceanCurrent()
        self.reward_fn = reward_fn or default_reward
        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(13,), dtype=np.float32)
        self.ep = self.cfg
        self.x = np.zeros(13)

    # ---- reference --------------------------------------------------------------------
    def reference(self, t):
        """(position NED (3,), yaw [rad]) of the reference at time t."""
        c = self.ep
        p0 = np.asarray(c.target_pos, float)
        if c.scenario == "station_keeping":
            return p0, c.target_yaw
        if c.path == "line":
            return p0 + np.array([c.path_speed * t, 0.0, 0.0]), c.target_yaw
        w = c.path_speed / c.path_radius
        pos = p0 + c.path_radius * np.array([np.cos(w * t), np.sin(w * t), 0.0])
        return pos, w * t + np.pi / 2

    # ---- helpers ----------------------------------------------------------------------
    def _errors(self):
        p_ref, yaw_ref = self.reference(self.t)
        R = quat_to_rot(self.x[3:7])
        e_pos_b = R.T @ (p_ref - self.x[:3])
        q_ref = quat_from_euler(0.0, 0.0, yaw_ref)
        q_err = quat_error(q_ref, self.x[3:7])
        return e_pos_b, q_err

    def _obs(self):
        e_pos_b, q_err = self._errors()
        return np.concatenate([e_pos_b, q_err, self.x[7:]]).astype(np.float32)

    # ---- gym API ----------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ep = replace(self.cfg, **(options or {}))
        c, rng = self.ep, self.np_random
        # Domain randomisation of the model and the current
        u = lambda f: 1.0 + rng.uniform(-f, f, size=6)
        self.drag_scale = dict(lin=u(c.drag_uncertainty), quad=u(c.drag_uncertainty),
                               added_mass=u(c.added_mass_uncertainty))
        self.dyn.set_scales(self.drag_scale["lin"], self.drag_scale["quad"], self.drag_scale["added_mass"])
        self.current.reset(rng, c.current_mode, c.current_speed_max, tau=c.current_tau, sigma=c.current_sigma)
        # Initial state around the reference
        self.t, self.k = 0.0, 0
        p_ref, yaw_ref = self.reference(0.0)
        pos = p_ref + rng.uniform(-c.init_pos_range, c.init_pos_range, size=3)
        pos[2] = max(pos[2], 1.0)
        q = quat_from_euler(rng.uniform(-c.init_att_range, c.init_att_range),
                            rng.uniform(-c.init_att_range, c.init_att_range),
                            yaw_ref + rng.uniform(-c.init_yaw_range, c.init_yaw_range))
        self.x = np.concatenate([pos, q, np.zeros(6)])
        self.thr.reset()
        self.f = self.thr.f.copy()
        self.a_prev = np.zeros(8)
        self.v_c = self.current.v.copy()
        return self._obs(), self._info(np.zeros(8), False)

    def _info(self, a, saturated):
        e_pos_b, q_err = self._errors()
        return dict(current_ned=self.v_c.copy(), thruster_force=self.f.copy(),
                    saturated=saturated, e_pos_norm=float(np.linalg.norm(e_pos_b)),
                    e_ang=float(quat_angle(q_err)), state=self.x.copy(), t=self.t,
                    drag_scale={k: v.copy() for k, v in self.drag_scale.items()})

    def step(self, action):
        c = self.ep
        a_raw = np.asarray(action, dtype=float)
        a = np.clip(a_raw, -1.0, 1.0)
        self.f = self.thr.step(a, c.dt)
        tau = self.thr.wrench(self.f)
        self.v_c = self.current.step(c.dt, self.np_random)
        h = c.dt / c.substeps
        for _ in range(c.substeps):
            self.x = self.dyn.step(self.x, tau, self.v_c, h)
        self.t += c.dt
        self.k += 1

        info = self._info(a, bool(np.any(np.abs(a_raw) > 1.0)))
        out = bool(info["e_pos_norm"] > c.max_dist or self.x[2] < 0.0 or not np.all(np.isfinite(self.x)))
        ctx = dict(e_pos_norm=info["e_pos_norm"], e_ang=info["e_ang"], v_lin=self.x[7:10],
                   v_ang=self.x[10:13], action=a, prev_action=self.a_prev, out_of_bounds=out,
                   tol_pos=c.tol_pos, tol_ang=c.tol_ang, w=c.reward_weights)
        reward = self.reward_fn(ctx)
        info["success"] = bool(info["e_pos_norm"] < c.tol_pos and info["e_ang"] < c.tol_ang)
        self.a_prev = a
        return self._obs(), reward, out, self.k >= c.max_steps, info
