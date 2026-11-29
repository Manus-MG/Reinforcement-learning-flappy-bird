# Reinforcement Learning: Flappy Bird

A small neural network learns to play Flappy Bird by trial and error, with no human examples.
It starts by flapping at random and dying in under 2 seconds. After about 15 minutes of training
on a laptop CPU (Apple M4), it passes more than 200 pipes in a row, on harder levels than the
original game.

A local web page lets you watch it learn live and see what the network sees and decides on every frame.

![Trained bird with the brain overlay](docs/demo.gif)

*The trained bird. Red box: the pipe it must pass next. Yellow: distance to that pipe. Blue: distance
to the top and bottom of the gap. Orange arrow: falling speed. Top bar: its decision and how sure it is.*

---

## Contents

1. [Quick start](#1-quick-start)
2. [What reinforcement learning is](#2-what-reinforcement-learning-is)
3. [The game as an RL problem](#3-the-game-as-an-rl-problem)
4. [Rewards and penalties](#4-rewards-and-penalties)
5. [Levels (curriculum learning)](#5-levels-curriculum-learning)
6. [The model (the bird's brain)](#6-the-model-the-birds-brain)
7. [How it learns: DQN](#7-how-it-learns-dqn)
8. [How it learns: PPO](#8-how-it-learns-ppo)
9. [Results](#9-results)
10. [The live training page](#10-the-live-training-page)
11. [Project structure](#11-project-structure)
12. [All commands](#12-all-commands)
13. [Change the experiment](#13-change-the-experiment)
14. [Glossary](#14-glossary)
15. [Credits](#15-credits)

---

## 1. Quick start

Needs Python 3.12 (3.10 or newer should work). No GPU is needed.

```bash
git clone https://github.com/Manus-MG/Reinforcement-learning-flappy-bird.git
cd Reinforcement-learning-flappy-bird
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# watch the included trained bird, with the brain view
.venv/bin/python live_train.py --watch models/live_ppo_s1.zip
# open http://127.0.0.1:8790

# or train a new bird from zero and watch it learn live (about 15 minutes)
.venv/bin/python live_train.py
```

Stop either one with `Ctrl+C`.

With [uv](https://docs.astral.sh/uv/) instead of pip:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

---

## 2. What reinforcement learning is

Reinforcement learning (RL) means learning by trial and error, the way you would train a dog:

- The dog tries something.
- If it did well, it gets a treat (a **reward**).
- If it did badly, it gets a "no" (a **penalty**, which is a negative reward).
- After many tries, it learns which actions bring treats.

Nobody shows the model the right move. It only gets a score after each move, and it changes itself
to get a higher total score.

### The main parts

| Part | Meaning | In this project |
|---|---|---|
| **Agent** | The learner | The bird's neural network |
| **Environment** | The world the agent acts in | The Flappy Bird game |
| **State** (observation) | What the agent sees now | 12 numbers: pipe positions, gap edges, bird height, speed, tilt |
| **Action** | What the agent can do | `0` = do nothing, `1` = flap |
| **Reward** | A score after each action | +1 for a pipe, −1 for a crash, and others (see section 4) |
| **Episode** | One full game | From start until the bird crashes |
| **Policy** | The agent's rule for choosing actions | What training improves |

### The loop

This runs 30 times per game second:

```
        ┌──────────────── action (flap / wait) ────────────────┐
        │                                                       ▼
   ┌─────────┐                                           ┌─────────────┐
   │  Agent  │                                           │ Environment │
   │ (brain) │                                           │   (game)    │
   └─────────┘                                           └─────────────┘
        ▲                                                       │
        └───────── new state (12 numbers) + reward ─────────────┘
```

In code, using the standard [Gymnasium](https://gymnasium.farama.org/) API:

```python
state, info = env.reset()             # start a new game
done = False
while not done:
    action = agent.pick(state)        # 0 = wait, 1 = flap
    state, reward, terminated, truncated, info = env.step(action)
    agent.learn(state, reward)
    done = terminated or truncated    # crashed, or hit the time limit
```

### Three ideas behind every RL method

**Value.** The agent learns how much total future reward to expect from a situation. Example: the
bird is falling just above the bottom pipe. "Wait" is worth about −1, because it will crash. "Flap"
is worth about +3, because it will probably pass this pipe and a few more. So it flaps.

**Discount (gamma).** A flap now can save the bird 20 frames later, so the agent must link today's
action to a later reward. Gamma (0.99 here) sets how much future rewards count. A reward 1 step away
counts 99%. A reward 100 steps away counts about 37%. This is how the bird learns to plan ahead.

**Explore vs exploit.** *Exploit* means doing what it already thinks is best. *Explore* means trying
something else, to learn. Without exploring, the agent can get stuck on a bad habit it never tests.

---

## 3. The game as an RL problem

The game comes from the [`flappy-bird-gymnasium`](https://github.com/markub3327/flappy-bird-gymnasium)
package. Each frame, the game measures the scene and gives the agent **12 numbers**. The network
never sees the picture. It sees only these numbers:

| # | Input | Meaning | Scaled by |
|---|---|---|---|
| 0 | pipe 1 x | horizontal position of the nearest pipe | ÷ 288 (screen width) |
| 1 | pipe 1 gap top | where the gap starts (bottom edge of the upper pipe) | ÷ 512 (screen height) |
| 2 | pipe 1 gap bottom | where the gap ends (top edge of the lower pipe) | ÷ 512 |
| 3–5 | pipe 2 x, gap top, gap bottom | same for the next pipe | |
| 6–8 | pipe 3 x, gap top, gap bottom | same for the pipe after that | |
| 9 | bird y | bird height from the top | ÷ 512 |
| 10 | bird speed | vertical speed, positive means falling | ÷ 10 |
| 11 | bird tilt | rotation of the bird | ÷ 90 |

Dividing ("scaling") keeps every number roughly between −1 and 1, which neural networks learn from
more easily. A pipe that is not on screen yet is sent as x = 1.0 (far right), gap 0 to 1.

There are **2 actions**: `0` (do nothing, gravity pulls the bird down) and `1` (flap, the bird jumps up).

The brain does not measure distances. The game does that and hands over the 12 numbers. The brain
only learns what to do with them.

---

## 4. Rewards and penalties

The base game already gives some rewards. `flappy_env.py` adds two more on top.

| Event | Reward | Source | Why |
|---|---|---|---|
| Each frame alive | +0.1 | base game | Staying alive is good |
| Pass a pipe | +1.0 | base game | The real goal |
| Touch the top of the screen | −0.5 | base game | Stops it from hiding above the pipes |
| Crash (game ends) | −1.0 | base game | Penalty |
| Beat its best score so far (across all games) | +0.5 per new pipe | **ours** | "Do better than before" |
| Reach a new level | +2.0 | **ours** | "Pass the next level" |

**Reward hacking.** The agent maximizes the number you give it, not the goal you had in mind. For
example, if "alive" paid too much, the bird might learn to survive without caring about pipes. So
the main reward (pipes) stays bigger than the small helper rewards, and both bonuses are tied to
passing pipes, so they cannot be farmed.

The rules are covered by unit tests in `tests/test_rewards.py`.

---

## 5. Levels (curriculum learning)

The original game has no levels. We add them: the gap between pipes shrinks as the bird gets better.

| Level | Starts at | Pipe gap |
|---|---|---|
| 1 | 0 pipes | 130 px (easy) |
| 2 | 10 pipes | 115 px |
| 3 | 25 pipes | 100 px (original game) |
| 4 | 50 pipes | 90 px (harder than the original) |

Making the task harder as the agent improves is called **curriculum learning**. It works like school:
easy lessons first. The new gap applies only to pipes that appear after the level-up, so no pipe
jumps on screen. Each new game starts again at level 1.

Run without levels: `train.py --no-levels`.

---

## 6. The model (the bird's brain)

The model is a small neural network called an MLP (multi-layer perceptron). It is **not** a large
language model. An LLM is far too slow to decide 30 times a second, and it would learn worse.

PPO's network (DQN's is the same shape with 256 neurons per layer):

```
12 inputs  →  layer 1: 128 neurons  →  layer 2: 128 neurons  →  2 outputs (flap / wait)
```

- Each neuron takes every number from the layer before, multiplies each by a **weight**, adds them up,
  and squashes the result (PPO uses `tanh`, DQN uses `ReLU`).
- The PPO model has **36,739 weights** in total (its policy part plus its value part).
- At the start the weights are random, so the bird acts at random.
- **Training only changes these weights.** Nobody writes a rule like "flap when low".

---

## 7. How it learns: DQN

**DQN** (Deep Q-Network, DeepMind, 2015) learns a score for each button: "if I press this now, how
much total reward will I get from here on?" That score is called a **Q value**.

```
12 numbers → network → Q(wait) = 11.1, Q(flap) = 12.3 → press the bigger one → flap
```

How it learns:

1. The bird plays and stores every move `(state, action, reward, next state)` in a big list called the
   **replay buffer** (200,000 moves here).
2. Every 4 frames, it takes 64 random old moves from the list.
3. For each one it computes a target: `reward + gamma × best Q of the next state`.
4. It nudges the weights so its Q guess moves closer to the target (gradient descent).
5. **Epsilon** controls exploring: at first 20% of moves are random, falling to 0% over training.
   It does not start at 100% random, because a bird that flaps half the time hits the ceiling at once.

Two tricks keep DQN stable:

- **Replay buffer:** random old moves stop it from learning only from the last few seconds.
- **Target network:** a frozen copy of the network computes the targets and is refreshed every 2,000
  steps. Without it, the network chases its own moving guesses.

Everyday picture: a student who keeps studying old exam papers.

---

## 8. How it learns: PPO

**PPO** (Proximal Policy Optimization, OpenAI, 2017) learns the chance of pressing each button:
"flap 83%, wait 17%". It also learns a separate **value** guess: how much reward to expect from here.

```
12 numbers → network → flap 83% / wait 17% → do it → was it better or worse than expected?
```

How it learns:

1. 8 copies of the game run at once, each for 1,024 frames.
2. For every move it checks the **advantage**: did things go better than its value guess expected?
3. Better than expected: make that move more likely. Worse: make it less likely.
4. It changes the weights only a little each time ("proximal" means "stay close", clip range 0.2).
   This stops one bad update from wiping out what it already learned.
5. It throws the moves away and plays fresh ones. There is no replay buffer.

Everyday picture: a player who plays a few rounds, then adjusts their habits a bit.

### DQN vs PPO

| | DQN | PPO |
|---|---|---|
| Network outputs | A score (Q value) per button | A chance per button, plus a value guess |
| Learns from | Old moves saved in a buffer | Fresh moves only |
| Games running at once here | 1 | 8 |
| Size of each change | Can be big | Kept small on purpose |
| Explores by | Random moves (epsilon) | Sampling from its own chances |

Both use the ready, tested versions from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
The settings are in `train.py` (`build_model`).

---

## 9. Results

Each model played 20 test games, with a cap of 10,000 frames (about 5.5 minutes) per game.
Levels were on.

| Model | Training | Time on M4 CPU | Avg pipes | Best | Games ending on level 4 |
|---|---|---|---|---|---|
| Random actions | none | – | 0.06 | 1 | 0 / 20 |
| DQN | 1M steps | 4 min | 17.3 | 31 | 0 / 20 |
| DQN | 3M steps | 12 min | 35.4 | 49 | 0 / 20 |
| PPO | 3M steps | 4 min | 24.8 | 52 | 2 / 20 |
| PPO | 10M steps, seed 0 | 15 min | 210.6 | 264 | 19 / 20 |
| **PPO, live page run** | **10M steps, seed 1** | **about 15 min** | **245.0** | **264** | **20 / 20** |

- 264 pipes means the bird was still alive when the 10,000-frame cap ended the game.
- DQN's score jumped up and down between checks and stopped improving after about 1M steps.
- PPO improved steadily. Running 8 games at once gives it more practice per minute, and its small
  updates keep the progress it makes.
- Training used about 400 MB of RAM and 2 CPU threads.

Two PPO models are included in this repo:

- `models/live_ppo_s1.zip`: trained from zero on the live page (`live_train.py`, seed 1). The best model
  so far: it reached level 4 in all 20 test games.
- `models/ppo_levels_10m_best.zip`: the best checkpoint from `train.py --algo ppo --steps 10000000` (seed 0).

The other models are not committed. Train them again with the commands in section 12.

---

## 10. The live training page

```bash
.venv/bin/python live_train.py                                          # train from zero, watch live
.venv/bin/python live_train.py --watch models/ppo_levels_10m_best.zip   # watch a trained model only
```

Open http://127.0.0.1:8790. The server listens only on your own machine.

The page shows:

- **The game**, at normal speed, played by a copy of the latest brain. Training runs much faster in the
  background, and the copy is refreshed every 20,000 steps, so you can see the bird improve.
- **The overlay** on the game (untick "Draw what the brain sees" to hide it).
- **Inside the brain, this frame:**
  1. the 12 input numbers and what each one means in pixels,
  2. the value of every neuron in both hidden layers (blue is positive, orange is negative),
  3. the output: flap % and wait % (or Q values for DQN), and its guess of future reward.
- **Training stats:** steps, games played, average and best pipes, and a chart of progress.
- **The levels** table, with the bird's current level in bold.

Everything shown comes from the real network. `brain_view.py` runs the same forward pass the agent
uses, and its choice matches `model.predict` on every frame.

How it runs inside one Python process:

| Thread | Job |
|---|---|
| main | Training (PPO or DQN), as fast as the CPU allows, no drawing |
| demo | Plays the game at 30 fps with a copy of the brain, draws frames and the overlay |
| web | Serves the page, the video stream (MJPEG) and the numbers (`/stats`, JSON) |

Options: `--algo dqn`, `--steps 3000000`, `--port 8790`, `--sync-every 20000`, `--fps 30`.

---

## 11. Project structure

| File | What it does |
|---|---|
| `flappy_env.py` | The game plus our rewards and levels: the `FlappyLevels` wrapper and `make_env()` |
| `train.py` | Fast training with no UI (DQN or PPO). Saves to `models/`, graphs to `runs/` |
| `evaluate.py` | Tests a saved model. Can save an MP4 or open a game window |
| `live_train.py` | Training plus the live web page |
| `web/index.html` | The live page (plain HTML, CSS and JavaScript, no libraries) |
| `brain_view.py` | Runs the network on one frame, keeps every layer's output, draws the overlay |
| `random_agent.py` | The random-actions baseline |
| `make_gif.py` | Records `docs/demo.gif` |
| `tests/test_rewards.py` | Unit tests for the reward and level rules |
| `models/live_ppo_s1.zip` | Best included model, trained on the live page |
| `models/ppo_levels_10m_best.zip` | Included model from `train.py` |

Folders made when you run things (not committed): `runs/` (TensorBoard logs, `monitor.csv`),
`videos/`, and the other files in `models/`.

---

## 12. All commands

```bash
# tests for the reward and level rules
.venv/bin/python -m pytest -q

# random baseline
.venv/bin/python random_agent.py --episodes 50

# training without the UI
.venv/bin/python train.py --algo ppo --steps 10000000      # about 15 min
.venv/bin/python train.py --algo dqn --steps 3000000       # about 12 min
.venv/bin/python train.py --algo ppo --no-levels           # original game only

# testing a model
.venv/bin/python evaluate.py --model models/ppo_levels_10m_best.zip --episodes 20
.venv/bin/python evaluate.py --model models/ppo_levels_10m_best.zip --watch           # game window
.venv/bin/python evaluate.py --model models/ppo_levels_10m_best.zip --video videos/ppo.mp4

# training graphs
.venv/bin/tensorboard --logdir runs --host 127.0.0.1

# demo GIF
.venv/bin/python make_gif.py --model models/ppo_levels_10m_best.zip --out docs/demo.gif
```

`train.py` saves `models/<run>.zip` (the final model) and `models/<run>_best.zip` (the best one found
in a check every 50,000 steps). The run name is like `ppo_levels_s0`, or set it with `--name`.

---

## 13. Change the experiment

- **Rewards:** edit `BEST_SCORE_BONUS` and `LEVEL_UP_BONUS` in `flappy_env.py`, or add new rules in
  `FlappyLevels.step()`. Keep the pipe reward the biggest, and add a test in `tests/test_rewards.py`.
- **Levels:** edit the `LEVELS` list in `flappy_env.py`: `(pipes needed, gap in pixels)`.
- **Learning settings:** edit `build_model()` in `train.py` (learning rate, network size, gamma,
  exploration and more).
- **Longer games:** `MAX_EPISODE_STEPS` in `flappy_env.py` (20,000 frames during training).
- **Pixels instead of numbers:** the base game can return images, but that needs a convolutional
  network and hours of training. Use a GPU (for example Google Colab) for that.

---

## 14. Glossary

| Word | Meaning |
|---|---|
| Step | One frame: one action and one reward |
| Episode | One full game |
| Policy | The agent's rule for choosing actions |
| Value | Expected total future reward from a situation |
| Q value | Expected total future reward if you take one action now |
| Advantage | How much better an action turned out than the value guess expected |
| Gamma | How much future rewards count (0.99) |
| Epsilon | Share of random moves DQN makes to explore |
| Replay buffer | DQN's memory of old moves |
| Target network | DQN's frozen copy used to compute stable targets |
| Weights | The numbers inside the network that training changes |
| Wrapper | A class around the game that changes its rewards or rules |
| Curriculum learning | Making the task harder as the agent improves |

---

## 15. Credits

- Game: [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) (MIT)
- RL algorithms: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (MIT)
- API: [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (MIT)
- Network library: [PyTorch](https://pytorch.org/)
- DQN: Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015
- PPO: Schulman et al., *Proximal Policy Optimization Algorithms*, 2017
