"""Ocean current in the NED frame (irrotational, Fossen 2021 Ch. 10)."""
import numpy as np


class OceanCurrent:
    def __init__(self):
        self.mode = "none"
        self.v = np.zeros(3)
        self.v_mean = np.zeros(3)
        self.tau = 60.0
        self.sigma = 0.01

    def reset(self, rng, mode="constant", speed_max=0.3, vertical_frac=0.1, tau=60.0, sigma=0.01):
        """mode: 'none' | 'constant' | 'time_varying' (Ornstein-Uhlenbeck around a random mean)."""
        self.mode, self.tau, self.sigma = mode, tau, sigma
        if mode == "none":
            self.v_mean = np.zeros(3)
        else:
            speed = rng.uniform(0.0, speed_max)
            heading = rng.uniform(-np.pi, np.pi)
            vz = rng.uniform(-1.0, 1.0) * vertical_frac * speed_max
            self.v_mean = np.array([speed * np.cos(heading), speed * np.sin(heading), vz])
        self.v = self.v_mean.copy()

    def step(self, dt, rng):
        if self.mode == "time_varying":
            self.v = (self.v - (self.v - self.v_mean) / self.tau * dt
                      + self.sigma * np.sqrt(dt) * rng.standard_normal(3))
        return self.v.copy()
