"""Record a short GIF of a trained model, with the brain overlay drawn on top.

    .venv/bin/python make_gif.py --model models/ppo_levels_10m_best.zip --out docs/demo.gif
"""

import argparse
import os

from PIL import Image

from brain_view import draw_overlay, think
from evaluate import load
from flappy_env import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/ppo_levels_10m_best.zip")
    parser.add_argument("--out", default="docs/demo.gif")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--every", type=int, default=2, help="keep 1 frame in N (30 fps / 2 = 15 fps)")
    parser.add_argument("--no-overlay", action="store_true")
    args = parser.parse_args()

    policy = load(args.model).policy.to("cpu")
    policy.set_training_mode(False)
    env = make_env(render_mode="rgb_array")
    obs, _ = env.reset(seed=7)
    frames = []
    for step in range(int(args.seconds * 30)):
        frame = env.render()
        brain = think(policy, obs)
        if step % args.every == 0:
            if args.no_overlay:
                img = Image.fromarray(frame)
            else:
                img = draw_overlay(frame, obs, env.unwrapped._player_x, brain).resize((288, 512), Image.LANCZOS)
            frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
        obs, _, terminated, truncated, _ = env.step(brain["action"])
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 * args.every / 30), optimize=True)
    print(f"saved {args.out}, {len(frames)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
