"""Pembuat environment + kontroler SAC siap pakai (untuk evaluate.py Orang 4)."""
import json
from pathlib import Path

import numpy as np

from _paths import ensure_auv_sim  # noqa: F401
from auv_sim import AUVEnv, EnvConfig
from wrappers import WrenchIntegralWrapper

# Kurikulum arus: latih bertahap dari mudah ke sulit (lihat README).
STAGES = {
    "none":         dict(current_mode="none"),
    "constant":     dict(current_mode="constant", current_speed_max=0.3),
    "time_varying": dict(current_mode="time_varying", current_speed_max=0.3),
}


def make_env(env_kwargs=None, wrapper_kwargs=None):
    """AUVEnv (konfigurasi Orang 1) + wrapper DRL. env_kwargs -> field EnvConfig."""
    cfg = EnvConfig(**(env_kwargs or {}))
    return WrenchIntegralWrapper(AUVEnv(cfg), **(wrapper_kwargs or {}))


class SACController:
    """Muat model terlatih. Pemakaian (evaluasi):

        ctrl = SACController("runs/sac_seed0")
        env = ctrl.make_env(dict(current_mode="constant"))   # wrapper sama persis dgn training
        obs, info = env.reset(seed=123)
        while True:
            obs, r, term, trunc, info = env.step(ctrl.act(obs))
            if term or trunc: break
    """

    def __init__(self, run_dir, model_name="best_model.zip"):
        from stable_baselines3 import SAC
        from stable_baselines3.common.vec_env import VecNormalize
        run_dir = Path(run_dir)
        self.meta = json.loads((run_dir / "config.json").read_text())
        path = run_dir / model_name
        vn_path = run_dir / "vecnormalize.pkl"
        if not path.exists() or model_name == "final_model.zip":
            path = run_dir / "final_model.zip"
            if (run_dir / "vecnormalize_final.pkl").exists():
                vn_path = run_dir / "vecnormalize_final.pkl"
        self.model = SAC.load(str(path), device="cpu")
        self.obs_rms = None
        if vn_path.exists():
            import pickle
            with open(vn_path, "rb") as f:
                vn = pickle.load(f)
            self.obs_rms, self.clip_obs, self.eps = vn.obs_rms, vn.clip_obs, vn.epsilon

    def make_env(self, env_kwargs=None):
        kw = dict(self.meta["env_kwargs"])
        kw.update(env_kwargs or {})
        return make_env(kw, self.meta["wrapper_kwargs"])

    def act(self, obs):
        o = np.asarray(obs, dtype=np.float32)
        if self.obs_rms is not None:
            o = np.clip((o - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps),
                        -self.clip_obs, self.clip_obs)
        a, _ = self.model.predict(o, deterministic=True)
        return a
