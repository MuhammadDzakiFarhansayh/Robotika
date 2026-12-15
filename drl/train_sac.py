"""Training SAC untuk station-keeping BlueROV2 di arus laut.

Contoh:
    # Tahap 1: tanpa arus (cek pipeline & reward dulu)
    python train_sac.py --stage none --steps 200000 --seed 0 --out runs/s0_none
    # Tahap 2: lanjutkan dari tahap 1 dengan arus konstan acak
    python train_sac.py --stage constant --steps 300000 --seed 0 --init-from runs/s0_none --out runs/s0_const
    # Ulangi untuk seed 1, 2, ... (laporan: mean +- std antar seed)

Output di --out: best_model.zip, final_model.zip, vecnormalize.pkl, config.json,
checkpoints/, eval/evaluations.npz, tb/ (TensorBoard: tensorboard --logdir runs)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from common import STAGES, make_env


class SaveVecNormOnBest(BaseCallback):
    """Simpan statistik VecNormalize setiap ada best model baru (agar best_model bisa dipakai)."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        self.model.get_vec_normalize_env().save(self.path)
        return True


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(STAGES), default="constant")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--init-from", type=str, default=None, help="folder run sebelumnya (kurikulum)")
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--dofs", type=str, default="0,1,2,5", help="DOF wrench: 0..5 = X,Y,Z,K,M,N")
    p.add_argument("--no-integral", action="store_true", help="ablation: tanpa integral error di obs")
    p.add_argument("--drag-unc", type=float, default=0.2)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--eval-freq", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--buffer", type=int, default=300_000)
    p.add_argument("--net", type=str, default="256,256")
    p.add_argument("--threads", type=int, default=1, help="torch threads (CPU)")
    return p.parse_args()


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(STAGES[a.stage], drag_uncertainty=a.drag_unc, max_steps=a.max_steps)
    wrapper_kwargs = dict(dofs=tuple(int(d) for d in a.dofs.split(",")), use_integral=not a.no_integral)

    def thunk(rank):
        return lambda: Monitor(make_env(env_kwargs, wrapper_kwargs))

    Vec = SubprocVecEnv if a.n_envs > 1 else DummyVecEnv
    venv = Vec([thunk(i) for i in range(a.n_envs)])
    venv.seed(a.seed)
    eval_venv = DummyVecEnv([thunk(10_000)])
    eval_venv.seed(10_000 + a.seed)            # seed evaluasi terpisah dari training

    if a.init_from:
        prev = Path(a.init_from)
        vn_prev = prev / "vecnormalize_final.pkl"
        if not vn_prev.exists():
            vn_prev = prev / "vecnormalize.pkl"
        venv = VecNormalize.load(str(vn_prev), venv)
        venv.training = True
        model = SAC.load(str(prev / "final_model.zip"), env=venv, device="cpu")
        model.set_random_seed(a.seed)
        model.tensorboard_log = str(out / "tb")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
        net = [int(x) for x in a.net.split(",")]
        model = SAC("MlpPolicy", venv, learning_rate=a.lr, batch_size=a.batch, buffer_size=a.buffer,
                    learning_starts=5_000, gamma=0.99, tau=0.005, policy_kwargs=dict(net_arch=net),
                    seed=a.seed, device="cpu", verbose=1, tensorboard_log=str(out / "tb"))
    eval_venv = VecNormalize(eval_venv, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    meta = dict(env_kwargs=env_kwargs, wrapper_kwargs=wrapper_kwargs, args=vars(a))
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    vn_path = str(out / "vecnormalize.pkl")
    eval_cb = EvalCallback(eval_venv, best_model_save_path=str(out), log_path=str(out / "eval"),
                           eval_freq=max(a.eval_freq // a.n_envs, 1), n_eval_episodes=a.eval_episodes,
                           deterministic=True, callback_on_new_best=SaveVecNormOnBest(vn_path))
    ckpt_cb = CheckpointCallback(save_freq=max(50_000 // a.n_envs, 1), save_path=str(out / "checkpoints"),
                                 save_vecnormalize=True)

    t0 = time.time()
    model.learn(total_timesteps=a.steps, callback=[eval_cb, ckpt_cb],
                reset_num_timesteps=a.init_from is None, tb_log_name=f"{a.stage}_seed{a.seed}")
    dt = time.time() - t0
    model.save(str(out / "final_model.zip"))
    if not (out / "best_model.zip").exists():
        venv.save(vn_path)
    else:
        venv.save(str(out / "vecnormalize_final.pkl"))
    meta["train_seconds"] = dt
    meta["steps_per_second"] = a.steps / dt
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(f"selesai: {a.steps} step dalam {dt/60:.1f} menit ({a.steps/dt:.0f} step/detik)")


if __name__ == "__main__":
    main()
