"""Play Flappy Bird with random actions. This is the 'before training' baseline."""

import argparse

import numpy as np

from flappy_env import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()

    env = make_env()
    rng = np.random.default_rng(0)
    scores, lengths = [], []
    for ep in range(args.episodes):
        env.reset(seed=ep)
        done, steps, info = False, 0, {}
        while not done:
            # flap 1 time in 10, otherwise the bird hits the ceiling at once
            action = int(rng.random() < 0.1)
            _, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        scores.append(info["score"])
        lengths.append(steps)
    env.close()
    print(f"random agent, {args.episodes} games")
    print(f"  mean score {np.mean(scores):.2f}, max score {max(scores)}")
    print(f"  mean frames alive {np.mean(lengths):.1f}")


if __name__ == "__main__":
    main()
