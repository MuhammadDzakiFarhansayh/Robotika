"""BlueROV2 Heavy (8 x T200) parameters.

Source: M. von Benzon et al., "An Open-Source Benchmark Simulator: Control of a BlueROV2
Underwater Robot," J. Mar. Sci. Eng. 10(12), 1898, 2022. https://doi.org/10.3390/jmse10121898
  - Table A1  : mass, inertia, buoyancy, added mass, damping, thruster geometry
  - Eq. (18)  : thruster force F(V) polynomial        - Eq. (19): thruster dynamics K(s)
Frames: body x forward, y starboard, z down; origin at the centre of mass (paper Assumption 4).

Items to double-check against the PDF (see README, "Catatan sumber parameter"):
  * beta_3 (direction of thruster 3): the PDF text extracts as 3*pi/4, which is not a 45 deg
    vector; 3*pi/2 is used here (gives the symmetric, orthogonal surge/sway/yaw mixing).
  * Added-mass / damping values are listed as positive magnitudes in Table A1.
  * The paper's tether (tau_tet) is NOT modelled here (untethered AUV assumption).
"""
from dataclasses import dataclass, field, replace
import numpy as np


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def bluerov2_heavy_geometry():
    """Thruster positions r_i (8,3) [m] and unit thrust directions eps_i (8,3), body frame.

    T1-T4 horizontal (vectored 45 deg, z = +0.085 m), T5-T8 vertical (eps = [0,0,-1]: a positive
    command pushes the vehicle UP). Table A1 gives r_i = J3(alpha_i)[0.156 0.111 0.085]^T,
    alpha = {0, 5.05, 1.91, pi} (= the four corners; exact symmetric values used here) and
    eps_i = J3(beta_i)[1/sqrt2, -1/sqrt2, 0]^T, beta = {0, pi/2, 3pi/2*, pi}.
    """
    pos_h = np.array([[0.156, 0.111, 0.085], [0.156, -0.111, 0.085],
                      [-0.156, 0.111, 0.085], [-0.156, -0.111, 0.085]])
    base = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    betas = (0.0, np.pi / 2, 3 * np.pi / 2, np.pi)          # *beta_3: see module docstring
    dir_h = np.array([_rz(b) @ base for b in betas])
    pos_v = np.array([[0.120, 0.218, 0.0], [0.120, -0.218, 0.0],
                      [-0.120, 0.218, 0.0], [-0.120, -0.218, 0.0]])
    dir_v = np.tile([0.0, 0.0, -1.0], (4, 1))
    return np.vstack([pos_h, pos_v]), np.vstack([dir_h, dir_v])


@dataclass
class BlueROV2Params:
    g: float = 9.82
    rho: float = 1000.0
    m: float = 13.5                                     # kg
    volume: float = 0.0134                              # displaced volume [m^3]
    inertia: tuple = (0.26, 0.23, 0.37)                 # Ix, Iy, Iz [kg m^2]
    r_g: tuple = (0.0, 0.0, 0.0)                        # CG (body origin)
    r_b: tuple = (0.0, 0.0, -0.01)                      # CB, 1 cm above CG (z down)
    # Added mass magnitudes: X_u., Y_v., Z_w. [kg]; K_p., M_q., N_r. [kg m^2]
    added_mass: tuple = (6.36, 7.12, 18.68, 0.189, 0.135, 0.222)
    # Damping magnitudes, DOF order [u, v, w, p, q, r]
    d_lin: tuple = (13.7, 0.0, 33.0, 0.0, 0.8, 0.0)         # X_u, Y_v, Z_w, K_p, M_q, N_r
    d_quad: tuple = (141.0, 217.0, 190.0, 1.19, 0.47, 1.5)  # X_u|u|, Y_v|v|, Z_w|w|, K_p|p|, M_q|q|, N_r|r|
    thruster_pos: np.ndarray = field(default_factory=lambda: bluerov2_heavy_geometry()[0])
    thruster_dir: np.ndarray = field(default_factory=lambda: bluerov2_heavy_geometry()[1])
    # F(V), V in [-1, 1], N  (Eq. 18), coefficients of V^9 ... V^0
    thrust_poly: tuple = (-140.3, 0.0, 389.9, 0.0, -404.1, 0.0, 176.0, 0.0, 8.9, 0.0)
    # K(s) = (b1 s + b0) / (s^3 + a2 s^2 + a1 s + a0)  (Eq. 19), unity DC gain
    thruster_num: tuple = (6136.0, 108700.0)
    thruster_den: tuple = (1.0, 89.0, 9258.0, 108700.0)

    @property
    def W(self):
        return self.m * self.g

    @property
    def B(self):
        return self.rho * self.g * self.volume

    def allocation_matrix(self):
        """T (6x8): tau = T @ f, columns t_i = [eps_i ; r_i x eps_i]  (Eq. 15)."""
        cols = [np.concatenate([d, np.cross(r, d)])
                for r, d in zip(self.thruster_pos, self.thruster_dir)]
        return np.array(cols).T

    def neutral_buoyancy(self):
        """Copy with B = W (useful for validation tests)."""
        return replace(self, volume=self.m / self.rho)
