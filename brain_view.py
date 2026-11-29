"""Show what the agent really sees and computes on each frame.

Nothing here is a guess or a hand-written rule. Every number comes from:
    - the 12-number observation the game gives the agent, and
    - a real forward pass through the agent's neural network on those 12 numbers.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

# Screen and sprite sizes from flappy_bird_gymnasium/envs/constants.py
SCREEN_W, SCREEN_H = 288, 512
PIPE_W = 52
BIRD_W, BIRD_H = 34, 24
MAX_VEL_Y = 10

# What each of the 12 inputs means, in the order the game sends them.
INPUT_NAMES = [
    "pipe 1 x", "pipe 1 gap top", "pipe 1 gap bottom",
    "pipe 2 x", "pipe 2 gap top", "pipe 2 gap bottom",
    "pipe 3 x", "pipe 3 gap top", "pipe 3 gap bottom",
    "bird y", "bird speed", "bird tilt",
]
_SCALE = [SCREEN_W, SCREEN_H, SCREEN_H] * 3 + [SCREEN_H, MAX_VEL_Y, 90]
_UNIT = ["px", "px", "px"] * 3 + ["px", "px/frame", "deg"]


def decode_obs(obs: np.ndarray) -> list[dict]:
    """Turn the 12 normalized inputs back into pixels, as the game computed them."""
    rows = []
    for name, value, scale, unit in zip(INPUT_NAMES, obs, _SCALE, _UNIT):
        rows.append({"name": name, "input": round(float(value), 3),
                     "real": round(float(value) * scale, 1), "unit": unit})
    return rows


def think(policy, obs: np.ndarray) -> dict:
    """Run the network on one observation and keep every layer's output."""
    x = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
    hidden = []
    with torch.no_grad():
        if hasattr(policy, "q_net"):  # DQN: network outputs one score (Q value) per action
            h = x
            for layer in policy.q_net.q_net:
                h = layer(h)
                if not isinstance(layer, nn.Linear):
                    hidden.append(h[0].tolist())
            q = h[0].tolist()
            probs = None
            value = max(q)
            action = int(np.argmax(q))
            out = {"kind": "dqn", "q": [round(v, 3) for v in q]}
        else:  # PPO: network outputs flap/wait probabilities, plus a separate value guess
            h = x
            for layer in policy.mlp_extractor.policy_net:
                h = layer(h)
                if not isinstance(layer, nn.Linear):
                    hidden.append(h[0].tolist())
            logits = policy.action_net(h)[0]
            probs = torch.softmax(logits, dim=0).tolist()
            value = float(policy.value_net(policy.mlp_extractor.value_net(x))[0, 0])
            action = int(np.argmax(probs))
            out = {"kind": "ppo", "logits": [round(float(v), 3) for v in logits]}
    out.update(
        action=action,
        probs=[round(p, 4) for p in probs] if probs else None,
        value=round(float(value), 2),
        hidden=[[round(v, 3) for v in layer] for layer in hidden],
        inputs=decode_obs(obs),
    )
    return out


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


FONT = _font(20)
FONT_BIG = _font(30)


def draw_overlay(frame: np.ndarray, obs: np.ndarray, bird_x: float, brain: dict,
                 scale: int = 2) -> Image.Image:
    """Draw the agent's inputs and decision on top of the game frame."""
    img = Image.fromarray(frame).resize((SCREEN_W * scale, SCREEN_H * scale), Image.NEAREST)
    d = ImageDraw.Draw(img, "RGBA")
    s = scale

    bird_y = float(obs[9]) * SCREEN_H
    vel = float(obs[10]) * MAX_VEL_Y
    cx, cy = (bird_x + BIRD_W / 2) * s, (bird_y + BIRD_H / 2) * s

    pipes = [(float(obs[i]) * SCREEN_W, float(obs[i + 1]) * SCREEN_H, float(obs[i + 2]) * SCREEN_H)
             for i in (0, 3, 6)]
    # The pipe the bird must get through next: the first one whose right edge is still ahead.
    target = next((i for i, (px, _, _) in enumerate(pipes) if px + PIPE_W > bird_x), None)

    for i, (px, top, bottom) in enumerate(pipes):
        if px >= SCREEN_W:
            continue  # not on screen yet: the game sends "far away" for it
        color = (255, 60, 60, 255) if i == target else (255, 255, 255, 160)
        d.rectangle([px * s, top * s, (px + PIPE_W) * s, bottom * s], outline=color, width=3)
        d.text((px * s + 6, top * s + 6), f"P{i + 1}", fill=color, font=FONT)

    if target is not None:
        px, top, bottom = pipes[target]
        edge_x = max(px, bird_x + BIRD_W)
        # horizontal distance to the gap
        d.line([cx, cy, edge_x * s, cy], fill=(255, 220, 0, 255), width=3)
        dx = px - (bird_x + BIRD_W)
        d.text((max((cx + edge_x * s) / 2 - 30, cx + BIRD_W * s / 2 + 8), cy + 8), f"{dx:.0f} px", fill=(255, 220, 0, 255),
               font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))
        # lines to the top and bottom of the gap
        d.line([cx, cy, edge_x * s, top * s], fill=(0, 200, 255, 220), width=2)
        d.line([cx, cy, edge_x * s, bottom * s], fill=(0, 200, 255, 220), width=2)
        up = bird_y - top
        down = bottom - (bird_y + BIRD_H)
        d.text((edge_x * s + 6, top * s - 26), f"top {up:.0f} px above", fill=(0, 200, 255, 255),
               font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((edge_x * s + 6, bottom * s + 4), f"bottom {down:.0f} px below", fill=(0, 200, 255, 255),
               font=FONT, stroke_width=2, stroke_fill=(0, 0, 0))

    # speed arrow: down is positive in the game
    end_y = cy + vel * 6 * s / 2
    d.line([cx - 30, cy, cx - 30, end_y], fill=(255, 140, 0, 255), width=4)
    d.polygon([(cx - 38, end_y), (cx - 22, end_y), (cx - 30, end_y + (8 if vel >= 0 else -8))],
              fill=(255, 140, 0, 255))

    # decision banner
    flap = brain["action"] == 1
    if brain["probs"]:
        conf = brain["probs"][brain["action"]] * 100
        label = f"{'FLAP' if flap else 'WAIT'}  {conf:.0f}% sure"
    else:
        label = f"{'FLAP' if flap else 'WAIT'}  Q {brain['q'][brain['action']]:.2f}"
    bg = (47, 111, 222, 220) if flap else (40, 40, 40, 190)
    d.rectangle([0, 0, SCREEN_W * s, 50], fill=bg)
    d.text((14, 8), label, fill=(255, 255, 255), font=FONT_BIG)
    d.text((SCREEN_W * s - 210, 14), f"expects {brain['value']:+.1f}", fill=(255, 255, 255), font=FONT)
    return img
