"""Train an agent on Flappy Bird with DQN or PPO (Stable-Baselines3).

Examples:
    .venv/bin/python train.py --algo dqn --steps 1000000
    .venv/bin/python train.py --algo ppo --steps 1000000

Outputs (all inside this folder):
    models/<run>.zip        trained model
    models/<run>_best.zip   best model seen during periodic evaluation
    runs/<run>/             TensorBoard graphs and monitor.csv
"""

import argparse
import os
import time

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from flappy_env import make_env

HERE = os.path.dirname(os.path.abspath(__file__))


class GameStats(BaseCallback):
    """Log pipes passed and level reached per game to TensorBoard."""

    def __init__(self):
        super().__init__()
        self.scores, self.levels = [], []

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.scores.append(info.get("score", 0))
                self.levels.append(info.get("level", 1))
        if len(self.scores) >= 20:
            self.logger.record("game/score_mean", float(np.mean(self.scores)))
            self.logger.record("game/score_max", float(np.max(self.scores)))
            self.logger.record("game/level_mean", float(np.mean(self.levels)))
            self.scores, self.levels = [], []
        return True


def build_model(algo: str, env, log_dir: str, seed: int):
    if algo == "dqn":
        return DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=200_000,
            learning_starts=20_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=2_000,
            exploration_fraction=0.2,
            exploration_initial_eps=0.2,  # random flapping 50% of frames is hopeless
            exploration_final_eps=0.0,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir,
            seed=seed,
            device="cpu",
            verbose=0,
        )
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[128, 128]),
        tensorboard_log=log_dir,
        seed=seed,
        device="cpu",
        verbose=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ppo"], default="dqn")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-levels", action="store_true", help="train on the original game only")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    torch.set_num_threads(2)  # keep the Mac usable while training
    run = args.name or f"{args.algo}_{'nolevels' if args.no_levels else 'levels'}_s{args.seed}"
    log_dir = os.path.join(HERE, "runs")
    model_dir = os.path.join(HERE, "models")
    os.makedirs(os.path.join(log_dir, run), exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    use_levels = not args.no_levels
    n_envs = 1 if args.algo == "dqn" else 8
    env = make_vec_env(
        lambda: make_env(use_levels=use_levels),
        n_envs=n_envs,
        seed=args.seed,
        monitor_dir=os.path.join(log_dir, run),
        monitor_kwargs=dict(info_keywords=("score", "level")),
    )
    # Evaluate on the real game levels too, with no randomness in the agent.
    eval_env = Monitor(make_env(use_levels=use_levels, max_steps=10_000))
    eval_cb = EvalCallback(
        eval_env,
        n_eval_episodes=5,
        eval_freq=max(50_000 // n_envs, 1),
        best_model_save_path=os.path.join(model_dir, f"{run}_bestdir"),
        log_path=os.path.join(log_dir, run),
        deterministic=True,
        verbose=1,
    )

    model = build_model(args.algo, env, log_dir, args.seed)
    print(f"training {run} for {args.steps:,} steps")
    start = time.time()
    model.learn(total_timesteps=args.steps, callback=[GameStats(), eval_cb], tb_log_name=run)
    model.save(os.path.join(model_dir, run))
    best = os.path.join(model_dir, f"{run}_bestdir", "best_model.zip")
    if os.path.exists(best):
        os.replace(best, os.path.join(model_dir, f"{run}_best.zip"))
        os.rmdir(os.path.dirname(best))
    print(f"done in {(time.time() - start) / 60:.1f} min, saved models/{run}.zip")


if __name__ == "__main__":
    main()
