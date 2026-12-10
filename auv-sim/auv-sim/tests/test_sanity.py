import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from auv_sim import AUVEnv, EnvConfig, BlueROV2Params, AUVDynamics, ThrusterModel
from auv_sim.quat import quat_to_rot, quat_from_euler, quat_to_euler

PARAMS = BlueROV2Params()
P = PARAMS.neutral_buoyancy()


def _x0(nu=None):
    x = np.zeros(13)
    x[2] = 5.0
    x[3] = 1.0
    if nu is not None:
        x[7:] = nu
    return x


def _terminal_speed(lin, quad, force):
    """Steady speed from lin*v + quad*v^2 = force (force >= 0)."""
    return force / lin if quad == 0 else (-lin + np.sqrt(lin**2 + 4 * quad * force)) / (2 * quad)


# ---------------------------------------------------------------- parameters vs paper
def test_parameters_match_paper_table_A1():
    p = PARAMS
    assert p.m == 13.5 and p.inertia == (0.26, 0.23, 0.37)
    assert p.W == pytest.approx(132.57, abs=0.01) and p.B == pytest.approx(131.59, abs=0.01)
    assert p.added_mass == (6.36, 7.12, 18.68, 0.189, 0.135, 0.222)


def test_thruster_force_curve_and_k_of_s():
    thr = ThrusterModel(PARAMS)
    assert thr.cmd_to_force(1.0) == pytest.approx(30.4, abs=0.01)     # F(1) from Eq. (18)
    assert thr.cmd_to_force(-0.5) == pytest.approx(-thr.cmd_to_force(0.5))
    # K(s): unity DC gain -> steady output equals the static force
    for _ in range(400):
        f = thr.step(np.full(8, 0.6), 0.01)
    assert np.allclose(f, thr.cmd_to_force(0.6), rtol=1e-4)


def test_max_speeds_match_paper_table_4():
    """Paper Table 4: max speed 0.72 / 0.63 / 0.71 m/s (surge/sway/heave) at 85 / 85 / 120 N."""
    thr = ThrusterModel(PARAMS)
    T = thr.T
    f1 = thr.cmd_to_force(1.0)
    Fx = abs(T[0] @ (np.array([1, 1, -1, -1, 0, 0, 0, 0]) * f1))
    Fy = abs(T[1] @ (np.array([-1, 1, -1, 1, 0, 0, 0, 0]) * f1))
    Fz = abs(T[2] @ (np.array([0, 0, 0, 0, 1, 1, 1, 1]) * f1))
    assert Fx == pytest.approx(85, abs=2) and Fy == pytest.approx(85, abs=2) and Fz == pytest.approx(120, abs=2)
    d1, d2 = PARAMS.d_lin, PARAMS.d_quad
    assert _terminal_speed(d1[0], d2[0], Fx) == pytest.approx(0.72, abs=0.02)
    assert _terminal_speed(d1[1], d2[1], Fy) == pytest.approx(0.63, abs=0.02)
    assert _terminal_speed(d1[2], d2[2], Fz) == pytest.approx(0.71, abs=0.02)


# ---------------------------------------------------------------- allocation / maths
def test_allocation_matrix_full_rank_and_orthogonal_horizontal_modes():
    T = P.allocation_matrix()
    assert T.shape == (6, 8) and np.linalg.matrix_rank(T) == 6
    surge, sway, yaw = np.array([1, 1, -1, -1]), np.array([-1, 1, -1, 1]), np.array([-1, 1, 1, -1])
    Th = T[:, :4]
    assert abs(Th[0] @ sway) < 1e-9 and abs(Th[0] @ yaw) < 1e-9     # surge mode has no sway/yaw force
    assert abs(Th[1] @ surge) < 1e-9 and abs(Th[5] @ surge) < 1e-9


def test_allocate_roundtrip():
    thr = ThrusterModel(P)
    tau = np.array([20.0, 5.0, -10.0, 1.0, -1.0, 2.0])
    a, sat = thr.allocate(tau)
    assert not sat
    assert np.allclose(thr.wrench(thr.cmd_to_force(a)), tau, atol=1e-2)


def test_euler_quat_roundtrip():
    e = (0.2, -0.3, 1.1)
    assert np.allclose(quat_to_euler(quat_from_euler(*e)), e)
    R = quat_to_rot(quat_from_euler(0, 0, np.pi / 2))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])   # yaw 90 deg: body x -> NED y (east)


# ---------------------------------------------------------------- dynamics
def test_free_decay_no_input():
    dyn = AUVDynamics(P)
    x = _x0([0.5, 0, 0, 0, 0, 0])
    for _ in range(3000):
        x = dyn.step(x, np.zeros(6), np.zeros(3), 0.01)
    assert np.linalg.norm(x[7:]) < 0.02


def test_terminal_heave_speed_matches_drag_balance():
    # Heave is used (not surge): straight-line surge is an unstable equilibrium because of the
    # Munk moment and weak yaw damping, so it spirals from tiny numerical noise.
    dyn, thr = AUVDynamics(P), ThrusterModel(P)
    a = np.array([0.0] * 4 + [0.3] * 4)
    tau = thr.wrench(thr.cmd_to_force(a))
    assert np.allclose(tau[[0, 1, 3, 4, 5]], 0.0, atol=1e-9)   # pure heave (upward: tau_z < 0)
    x = _x0()
    for _ in range(6000):
        x = dyn.step(x, tau, np.zeros(3), 0.01)
    w_exp = _terminal_speed(P.d_lin[2], P.d_quad[2], abs(tau[2]))
    assert x[9] == pytest.approx(-w_exp, rel=1e-3)


def test_drifts_with_current_when_unactuated():
    dyn = AUVDynamics(P)
    vc = np.array([0.3, 0.1, 0.05])
    x = _x0()
    for _ in range(8000):
        x = dyn.step(x, np.zeros(6), vc, 0.01)
    v_ned = quat_to_rot(x[3:7]) @ x[7:10]
    assert np.allclose(v_ned, vc, atol=1e-3)


def test_formulations_agree_without_current():
    a, b = AUVDynamics(P, "relative"), AUVDynamics(P, "benzon")
    x = _x0([0.3, -0.2, 0.1, 0.05, -0.03, 0.2])
    tau = np.array([5.0, -3.0, 2.0, 0.1, 0.2, -0.3])
    assert np.allclose(a.derivs(x, tau, np.zeros(3)), b.derivs(x, tau, np.zeros(3)))


def test_quaternion_stays_unit_and_finite():
    env = AUVEnv(EnvConfig(current_mode="time_varying"))
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(400):
        _, _, term, trunc, _ = env.step(rng.uniform(-1, 1, 8))
        assert abs(np.linalg.norm(env.x[3:7]) - 1.0) < 1e-9
        assert np.all(np.isfinite(env.x))
        if term or trunc:
            break


# ---------------------------------------------------------------- gym API
def test_gym_api_and_seed_reproducibility():
    check_env(AUVEnv(), skip_render_check=True)
    runs = []
    for _ in range(2):
        env = AUVEnv(EnvConfig(current_mode="time_varying"))
        obs, _ = env.reset(seed=123)
        rng = np.random.default_rng(1)
        for _ in range(50):
            obs, r, *_ = env.step(rng.uniform(-1, 1, 8))
        runs.append(obs)
    assert np.allclose(runs[0], runs[1])


def test_scenarios_and_observation_shape():
    for sc, path in [("station_keeping", "line"), ("path_following", "line"), ("path_following", "circle")]:
        env = AUVEnv()
        obs, info = env.reset(seed=0, options=dict(scenario=sc, path=path))
        assert obs.shape == (13,) and obs.dtype == np.float32
        obs, r, term, trunc, info = env.step(np.zeros(8))
        assert np.isfinite(r)
