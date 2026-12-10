"""6-DOF AUV dynamics with quaternion kinematics and ocean current (Fossen, 2021).

State x (13): [p_ned(3), q(4), nu(6)],  nu = [u v w p q r] (body frame, absolute velocity).

Model, with nu_r = nu - nu_c and nu_c = [R^T v_c^n ; 0] (irrotational current):
    M nu_r_dot + C(nu_r) nu_r + D(nu_r) nu_r + g(q) = tau
    nu_dot = nu_r_dot + nu_c_dot,   nu_c_dot = [-omega x v_c^b ; 0]
M = M_RB + M_A (diagonal blocks, CG offset enters only through g), C = C_RB + C_A built from
the total M (valid for symmetric M). D = diag(d_lin + d_quad |nu_r|).
"""
import numpy as np
from .quat import quat_mul, quat_normalize, quat_to_rot, skew


class AUVDynamics:
    def __init__(self, params, formulation="relative"):
        """formulation: 'relative' (default) integrates M nu_r_dot + C(nu_r) nu_r + D(nu_r) nu_r + g = tau
        (+ nu_c_dot term). 'benzon' uses von Benzon et al. Eq. (23): M nu_dot + C(nu) nu + D(nu_r) nu_r + g = tau
        (identical when there is no current)."""
        assert formulation in ("relative", "benzon")
        self.p = params
        self.formulation = formulation
        self.set_scales()

    def set_scales(self, drag_lin=None, drag_quad=None, added_mass=None):
        """Multiplicative per-DOF uncertainty factors (default 1 = nominal model)."""
        one = np.ones(6)
        self.s_lin = one if drag_lin is None else np.asarray(drag_lin, float)
        self.s_quad = one if drag_quad is None else np.asarray(drag_quad, float)
        self.s_am = one if added_mass is None else np.asarray(added_mass, float)
        p = self.p
        M_rb = np.diag([p.m, p.m, p.m, *p.inertia])
        M_a = np.diag(np.asarray(p.added_mass) * self.s_am)
        self.M = M_rb + M_a
        self.M_inv = np.linalg.inv(self.M)
        self.d_lin = np.asarray(p.d_lin) * self.s_lin
        self.d_quad = np.asarray(p.d_quad) * self.s_quad

    @staticmethod
    def _coriolis(M, nu):
        v1, v2 = nu[:3], nu[3:]
        a = M[:3, :3] @ v1 + M[:3, 3:] @ v2
        b = M[3:, :3] @ v1 + M[3:, 3:] @ v2
        C = np.zeros((6, 6))
        C[:3, 3:] = -skew(a)
        C[3:, :3] = -skew(a)
        C[3:, 3:] = -skew(b)
        return C

    def _restoring(self, R):
        p = self.p
        e_z = R.T @ np.array([0.0, 0.0, 1.0])
        f_g = p.W * e_z
        f_b = -p.B * e_z
        return -np.concatenate([f_g + f_b,
                                np.cross(p.r_g, f_g) + np.cross(p.r_b, f_b)])

    def derivs(self, x, tau, v_c_n):
        q, nu = x[3:7], x[7:]
        R = quat_to_rot(q)
        v_c_b = R.T @ v_c_n
        nu_c = np.concatenate([v_c_b, np.zeros(3)])
        nu_r = nu - nu_c
        D = self.d_lin + self.d_quad * np.abs(nu_r)
        if self.formulation == "benzon":
            C = self._coriolis(self.M, nu)
            nu_dot = self.M_inv @ (tau - C @ nu - D * nu_r - self._restoring(R))
        else:
            C = self._coriolis(self.M, nu_r)
            nu_r_dot = self.M_inv @ (tau - C @ nu_r - D * nu_r - self._restoring(R))
            nu_c_dot = np.concatenate([-np.cross(nu[3:], v_c_b), np.zeros(3)])
            nu_dot = nu_r_dot + nu_c_dot
        p_dot = R @ nu[:3]
        q_dot = 0.5 * quat_mul(q, np.concatenate([[0.0], nu[3:]]))
        return np.concatenate([p_dot, q_dot, nu_dot])

    def step(self, x, tau, v_c_n, h):
        """One RK4 step of size h (tau and current held constant). Quaternion re-normalised."""
        k1 = self.derivs(x, tau, v_c_n)
        k2 = self.derivs(x + 0.5 * h * k1, tau, v_c_n)
        k3 = self.derivs(x + 0.5 * h * k2, tau, v_c_n)
        k4 = self.derivs(x + h * k3, tau, v_c_n)
        xn = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        xn[3:7] = quat_normalize(xn[3:7])
        return xn
