"""Unit tests for the reward and level rules in flappy_env.FlappyLevels."""

import gymnasium as gym
import numpy as np
import pytest

from flappy_env import (
    BEST_SCORE_BONUS,
    LEVEL_UP_BONUS,
    LEVELS,
    FlappyLevels,
    gap_for_level,
    level_for_score,
    make_env,
)


class ScriptedGame(gym.Env):
    """A fake game whose score follows a fixed script, one value per step."""

    observation_space = gym.spaces.Box(-1, 1, (12,), np.float64)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, scores, base_reward=0.1):
        self.scores = scores
        self.base_reward = base_reward
        self._pipe_gap = 100
        self.gap_at_reset = None
        self.i = 0

    def reset(self, seed=None, options=None):
        self.gap_at_reset = self._pipe_gap
        self.i = 0
        return np.zeros(12), {"score": 0}

    def step(self, action):
        score = self.scores[self.i]
        self.i += 1
        done = self.i >= len(self.scores)
        return np.zeros(12), self.base_reward, done, False, {"score": score}


def run(env, steps):
    env.reset()
    return [env.step(0) for _ in range(steps)]


def test_level_for_score_boundaries():
    assert level_for_score(0) == 1
    assert level_for_score(9) == 1
    assert level_for_score(10) == 2
    assert level_for_score(24) == 2
    assert level_for_score(25) == 3
    assert level_for_score(50) == 4
    assert level_for_score(10_000) == len(LEVELS)


def test_no_bonus_when_score_does_not_change():
    env = FlappyLevels(ScriptedGame([0, 0, 0]))
    rewards = [r for _, r, *_ in run(env, 3)]
    assert rewards == pytest.approx([0.1, 0.1, 0.1])


def test_best_score_bonus_only_when_best_is_beaten():
    env = FlappyLevels(ScriptedGame([1, 1, 2]))
    rewards = [r for _, r, *_ in run(env, 3)]
    assert rewards == pytest.approx([0.1 + BEST_SCORE_BONUS, 0.1, 0.1 + BEST_SCORE_BONUS])


def test_best_score_is_kept_across_episodes():
    game = ScriptedGame([1, 2])
    env = FlappyLevels(game)
    run(env, 2)  # best becomes 2
    rewards = [r for _, r, *_ in run(env, 2)]  # same scores again: no new best
    assert rewards == pytest.approx([0.1, 0.1])
    assert env.best_score == 2


def test_level_up_bonus_and_gap_change():
    scores = list(range(1, 11))  # reaches 10 pipes on the last step
    env = FlappyLevels(ScriptedGame(scores))
    results = run(env, 10)
    _, last_reward, _, _, info = results[-1]
    assert info["level"] == 2
    assert last_reward == pytest.approx(0.1 + BEST_SCORE_BONUS + LEVEL_UP_BONUS)
    assert env.unwrapped._pipe_gap == gap_for_level(2)


def test_reset_goes_back_to_level_one_gap():
    game = ScriptedGame(list(range(1, 11)))
    env = FlappyLevels(game)
    run(env, 10)
    env.reset()
    assert env.level == 1
    assert game.gap_at_reset == gap_for_level(1)


def test_levels_off_keeps_original_gap_and_no_level_bonus():
    game = ScriptedGame(list(range(1, 11)))
    env = FlappyLevels(game, use_levels=False)
    results = run(env, 10)
    assert game._pipe_gap == 100
    assert results[-1][1] == pytest.approx(0.1 + BEST_SCORE_BONUS)


def test_crash_penalty_passes_through():
    env = FlappyLevels(ScriptedGame([0], base_reward=-1.0))
    _, reward, terminated, _, _ = run(env, 1)[0]
    assert reward == pytest.approx(-1.0)
    assert terminated


def test_real_game_smoke():
    env = make_env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (12,)
    assert info["level"] == 1
    assert env.unwrapped._pipe_gap == gap_for_level(1)
    for _ in range(50):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    env.close()
