"""Test a trained model and optionally record a video.

Examples:
    .venv/bin/python evaluate.py --model models/dqn_levels_s0_best.zip --episodes 20
    .venv/bin/python evaluate.py --model models/dqn_levels_s0_best.zip --video videos/dqn.mp4
    .venv/bin/python evaluate.py --model models/dqn_levels_s0_best.zip --watch   # opens a game window
"""

import argparse
import os
from collections import Counter

import imageio
import numpy as np
from stable_baselines3 import DQN, PPO

from flappy_env import make_env


def load(path: str):
    for cls in (DQN, PPO):
        try:
            return cls.load(path, device="cpu")
        except Exception:  # wrong class for this file, try the next one
            continue
    raise SystemExit(f"could not load {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--no-levels", action="store_true")
    parser.add_argument("--video", default=None, help="save the first game as mp4")
    parser.add_argument("--video-frames", type=int, default=1_800, help="60 s at 30 fps")
    parser.add_argument("--watch", action="store_true", help="show the game in a window")
    args = parser.parse_args()

    model = load(args.model)
    render_mode = "human" if args.watch else ("rgb_array" if args.video else None)
    env = make_env(render_mode=render_mode, use_levels=not args.no_levels, max_steps=args.max_steps)

    scores, levels, frames = [], [], []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=1000 + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            if args.video and ep == 0 and len(frames) < args.video_frames:
                frames.append(env.render())
        scores.append(info["score"])
        levels.append(info["level"])
        print(f"game {ep + 1:>2}: {info['score']:>4} pipes, level {info['level']}"
              f"{'  (hit time limit)' if truncated else ''}")
    env.close()

    print(f"\nmean {np.mean(scores):.1f} pipes, median {np.median(scores):.0f}, "
          f"max {max(scores)}, min {min(scores)}")
    for level, count in sorted(Counter(levels).items()):
        print(f"  ended on level {level}: {count} games")

    if args.video and frames:
        os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
        imageio.mimsave(args.video, [np.asarray(f) for f in frames], fps=30, macro_block_size=1)
        print(f"video saved: {args.video} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
