"""Thruster model (von Benzon et al. 2022, Eqs. 13, 18, 19).

command a in [-1,1] --F(V) polynomial--> force --K(s) 3rd-order lag--> actual force --T--> wrench.
K(s) is simulated exactly (zero-order-hold discretisation) so any control period dt works.
"""
import numpy as np


class ThrusterModel:
    def __init__(self, params, n=None):
        self.p = params
        self.T = params.allocation_matrix()              # (6, 8)
        self.T_pinv = np.linalg.pinv(self.T)             # (8, 6)
        self.n = self.T.shape[1]
        # Force polynomial and its inverse (monotone branch, up to the peak force)
        self._poly = np.asarray(params.thrust_poly, float)
        v = np.linspace(0.0, 1.0, 20001)
        f = np.polyval(self._poly, v)
        k = int(np.argmax(f))
        self._v_grid, self._f_grid = v[:k + 1], f[:k + 1]
        self.f_max = float(f[k])                         # peak force per thruster [N]
        # State-space (controllable canonical form) of K(s)
        b1, b0 = params.thruster_num
        _, a2, a1, a0 = params.thruster_den
        self._A = np.array([[0, 1, 0], [0, 0, 1], [-a0, -a1, -a2]], float)
        self._B = np.array([0.0, 0.0, 1.0])
        self._C = np.array([b0, b1, 0.0])
        self._disc = {}
        self.reset()

    # -- static part ---------------------------------------------------------------------
    def cmd_to_force(self, a):
        """a in [-1,1]^8 -> steady-state force [N] (saturates at |a| = 1)."""
        a = np.clip(np.asarray(a, float), -1.0, 1.0)
        return np.polyval(self._poly, a)

    def force_to_cmd(self, f):
        """Inverse of cmd_to_force on its monotone branch; |f| > f_max is clipped."""
        f = np.asarray(f, float)
        return np.sign(f) * np.interp(np.minimum(np.abs(f), self.f_max), self._f_grid, self._v_grid)

    # -- dynamic part --------------------------------------------------------------------
    def reset(self):
        self.x = np.zeros((self.n, 3))
        self.f = np.zeros(self.n)

    def _discretise(self, dt):
        if dt not in self._disc:
            lam, V = np.linalg.eig(self._A)
            Ad = (V @ np.diag(np.exp(lam * dt)) @ np.linalg.inv(V)).real
            Bd = np.linalg.solve(self._A, (Ad - np.eye(3)) @ self._B)
            self._disc[dt] = (Ad, Bd)
        return self._disc[dt]

    def step(self, a, dt):
        """Advance thruster dynamics by dt with command a held constant. Returns actual forces (n,)."""
        Ad, Bd = self._discretise(dt)
        u = self.cmd_to_force(a)
        self.x = self.x @ Ad.T + u[:, None] * Bd[None, :]
        self.f = self.x @ self._C
        return self.f.copy()

    def wrench(self, f):
        return self.T @ f

    def allocate(self, tau_des):
        """Helper for classical controllers (e.g. SMC): desired wrench (6,) -> action (8,).

        Pseudo-inverse + inverse force curve. Returns (action, saturated). If saturated, the
        achieved wrench differs from tau_des (direction is not preserved).
        """
        f = self.T_pinv @ np.asarray(tau_des, dtype=float)
        saturated = bool(np.any(np.abs(f) > self.f_max))
        return self.force_to_cmd(f), saturated
