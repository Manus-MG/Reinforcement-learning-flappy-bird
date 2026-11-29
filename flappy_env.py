"""Flappy Bird environment with our own rewards and levels.

The base game comes from the `flappy-bird-gymnasium` package. It already gives:
    +0.1 for each frame alive
    +1.0 for passing a pipe
    -0.5 for touching the top of the screen
    -1.0 for crashing (the episode ends)

This wrapper adds, on top of that:
    +BEST_SCORE_BONUS when the bird beats its best score so far (across all games)
    +LEVEL_UP_BONUS when the bird reaches a new level

Levels make the game harder as the bird gets better (curriculum learning).
Each level shrinks the gap between the top and bottom pipe. The new gap only
applies to pipes that spawn after the level-up, so no pipe jumps on screen.
"""

from __future__ import annotations

import flappy_bird_gymnasium  # noqa: F401  (registers FlappyBird-v0)
import gymnasium as gym
from gymnasium.wrappers import TimeLimit

# (pipes passed needed to enter the level, pipe gap in pixels)
# The original game uses a gap of 100 pixels.
LEVELS: list[tuple[int, int]] = [
    (0, 130),   # level 1: wide gap
    (10, 115),  # level 2
    (25, 100),  # level 3: original game
    (50, 90),   # level 4: harder than the original
]

BEST_SCORE_BONUS = 0.5
LEVEL_UP_BONUS = 2.0

# About 11 minutes of game time at 30 frames per second.
MAX_EPISODE_STEPS = 20_000


def level_for_score(score: int) -> int:
    """Return the level number (1-based) for a given number of pipes passed."""
    level = 1
    for index, (min_score, _gap) in enumerate(LEVELS):
        if score >= min_score:
            level = index + 1
    return level


def gap_for_level(level: int) -> int:
    return LEVELS[level - 1][1]


class FlappyLevels(gym.Wrapper):
    """Adds best-score bonus, level-up bonus and harder levels to Flappy Bird."""

    def __init__(self, env: gym.Env, use_levels: bool = True):
        super().__init__(env)
        self.use_levels = use_levels
        self.best_score = 0  # kept across episodes on purpose
        self.level = 1

    def _set_gap(self, gap: int) -> None:
        # The base game reads this value each time it spawns a new pipe.
        self.env.unwrapped._pipe_gap = gap

    def reset(self, **kwargs):
        self.level = 1
        if self.use_levels:
            self._set_gap(gap_for_level(1))
        obs, info = self.env.reset(**kwargs)
        info = dict(info, level=self.level, best_score=self.best_score)
        return obs, info

    def step(self, action):
        obs, base_reward, terminated, truncated, info = self.env.step(action)
        score = int(info.get("score", 0))
        bonus = 0.0

        if score > self.best_score:
            bonus += BEST_SCORE_BONUS * (score - self.best_score)
            self.best_score = score

        if self.use_levels:
            new_level = level_for_score(score)
            if new_level > self.level:
                bonus += LEVEL_UP_BONUS * (new_level - self.level)
                self.level = new_level
                self._set_gap(gap_for_level(new_level))

        info = dict(
            info,
            level=self.level,
            best_score=self.best_score,
            base_reward=float(base_reward),
            bonus=bonus,
        )
        return obs, float(base_reward) + bonus, terminated, truncated, info


def make_env(
    render_mode: str | None = None,
    use_levels: bool = True,
    max_steps: int = MAX_EPISODE_STEPS,
) -> gym.Env:
    """Build the game: 12 numbers as input, 2 actions (0 = wait, 1 = flap)."""
    env = gym.make("FlappyBird-v0", use_lidar=False, render_mode=render_mode)
    env = FlappyLevels(env, use_levels=use_levels)
    env = TimeLimit(env, max_episode_steps=max_steps)
    return env
