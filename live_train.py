"""Train Flappy Bird and watch it learn live in the browser.

    .venv/bin/python live_train.py            # then open http://127.0.0.1:8790

What runs:
    main thread    PPO (or DQN) training, as fast as the CPU allows (no drawing)
    demo thread    plays the game at 30 fps with a copy of the latest brain and draws it
    web thread     serves the page, the video stream and the numbers

Every --sync-every steps the demo gets a fresh copy of the brain, so you can see
the bird get better over time.
"""

import argparse
import copy
import io
import json
import os
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from brain_view import draw_overlay, think
from flappy_env import LEVELS, make_env
from train import build_model

HERE = os.path.dirname(os.path.abspath(__file__))


class Shared:
    """State shared between the threads."""

    def __init__(self, algo, total_steps):
        self.lock = threading.Lock()
        self.frame_ready = threading.Condition()
        self.frame = b""
        self.frame_raw = b""
        self.policy = None
        self.policy_step = 0
        self.stats = {
            "algo": algo.upper(),
            "total_steps": total_steps,
            "steps": 0,
            "steps_per_sec": 0,
            "games": 0,
            "best_score": 0,
            "mean_score": 0.0,
            "chart": [],          # [steps, mean score of last 50 training games]
            "demo": {"score": 0, "level": 1, "action": 0, "reward": 0.0, "games": []},
            "brain_step": 0,
            "levels": [{"pipes": p, "gap": g} for p, g in LEVELS],
            "status": "starting",
        }


class LiveCallback(BaseCallback):
    def __init__(self, shared: Shared, sync_every: int):
        super().__init__()
        self.shared = shared
        self.sync_every = sync_every
        self.next_sync = 0
        self.recent = deque(maxlen=50)
        self.best = 0
        self.games = 0
        self.t0 = time.time()

    def _sync(self):
        policy = copy.deepcopy(self.model.policy).to("cpu")
        policy.set_training_mode(False)
        with self.shared.lock:
            self.shared.policy = policy
            s = self.shared.stats
            s["brain_step"] = self.num_timesteps
            s["steps"] = self.num_timesteps
            s["steps_per_sec"] = int(self.num_timesteps / max(time.time() - self.t0, 1e-6))
            s["games"] = self.games
            s["best_score"] = self.best
            s["mean_score"] = float(np.mean(self.recent)) if self.recent else 0.0
            s["chart"].append([self.num_timesteps, round(s["mean_score"], 2)])
            s["status"] = "training"

    def _on_training_start(self):
        self._sync()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                score = int(info.get("score", 0))
                self.recent.append(score)
                self.best = max(self.best, score)
                self.games += 1
        if self.num_timesteps >= self.next_sync:
            self.next_sync = self.num_timesteps + self.sync_every
            self._sync()
        return True


def demo_loop(shared: Shared, fps: int, stop: threading.Event):
    env = make_env(render_mode="rgb_array", max_steps=10_000)
    obs, info = env.reset(seed=12345)
    frame_time = 1.0 / fps
    while not stop.is_set():
        start = time.time()
        with shared.lock:
            policy = shared.policy
        if policy is None:
            time.sleep(0.1)
            continue
        # 1. draw the state the agent is looking at, 2. run the network on it,
        # 3. draw what it saw and decided, 4. then do that action in the game.
        frame = env.render()
        brain = think(policy, obs)
        action = brain["action"]
        raw, over = io.BytesIO(), io.BytesIO()
        Image.fromarray(frame).resize((576, 1024), Image.NEAREST).save(raw, format="JPEG", quality=85)
        draw_overlay(frame, obs, env.unwrapped._player_x, brain).save(over, format="JPEG", quality=85)
        with shared.lock:
            shared.stats["brain"] = brain
        with shared.frame_ready:
            shared.frame = over.getvalue()
            shared.frame_raw = raw.getvalue()
            shared.frame_ready.notify_all()

        obs, reward, terminated, truncated, info = env.step(int(action))
        with shared.lock:
            d = shared.stats["demo"]
            d.update(score=int(info["score"]), level=int(info["level"]),
                     action=int(action), reward=round(float(reward), 2))
            if terminated or truncated:
                d["games"] = (d["games"] + [[shared.stats["brain_step"], int(info["score"])]])[-200:]

        if terminated or truncated:
            time.sleep(0.6)  # short pause so you can see the crash
            obs, info = env.reset()
        time.sleep(max(0.0, frame_time - (time.time() - start)))
    env.close()


def make_handler(shared: Shared):
    page_path = os.path.join(HERE, "web", "index.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", open(page_path, "rb").read())
            elif self.path == "/stats":
                with shared.lock:
                    body = json.dumps(shared.stats).encode()
                self._send(200, "application/json", body)
            elif self.path.startswith("/stream"):
                raw = "raw=1" in self.path
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        with shared.frame_ready:
                            shared.frame_ready.wait(timeout=1.0)
                            frame = shared.frame_raw if raw else shared.frame
                        if not frame:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                        self.wfile.write(frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self._send(404, "text/plain", b"not found")

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ppo"], default="ppo")
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sync-every", type=int, default=20_000, help="steps between brain copies")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--save", default=None, help="where to save the model at the end")
    parser.add_argument("--watch", default=None,
                        help="skip training, just show a saved model playing, e.g. models/ppo_levels_10m_best.zip")
    args = parser.parse_args()

    torch.set_num_threads(2)
    shared = Shared(args.algo, args.steps)
    stop = threading.Event()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(shared))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=demo_loop, args=(shared, args.fps, stop), daemon=True).start()
    print(f"open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)

    if args.watch:
        from evaluate import load
        model = load(args.watch)
        policy = model.policy.to("cpu")
        policy.set_training_mode(False)
        with shared.lock:
            shared.policy = policy
            shared.stats.update(status="watching", watch=os.path.basename(args.watch),
                                algo=type(model).__name__,
                                params=sum(p.numel() for p in policy.parameters()))
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return
        finally:
            stop.set()
            server.shutdown()

    n_envs = 1 if args.algo == "dqn" else 8
    env = make_vec_env(lambda: make_env(), n_envs=n_envs, seed=args.seed)
    model = build_model(args.algo, env, log_dir=None, seed=args.seed)
    with shared.lock:
        shared.stats["params"] = sum(p.numel() for p in model.policy.parameters())
    save = args.save or os.path.join(HERE, "models", f"live_{args.algo}_s{args.seed}")
    try:
        model.learn(total_timesteps=args.steps, callback=LiveCallback(shared, args.sync_every))
        with shared.lock:
            shared.stats["status"] = "finished"
        model.save(save)
        print(f"training finished, saved {save}.zip. Page stays open, Ctrl+C to stop.", flush=True)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.shutdown()


if __name__ == "__main__":
    main()
