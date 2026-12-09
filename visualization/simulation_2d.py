"""2D demonstration with the standard Gymnasium LunarLander renderer (plan, section 11.1).

No retraining: a saved agent is loaded and ``agent.act()`` drives the lander.

    python -m visualization.simulation_2d --algo q_learning --model models/<run_id>.npz --wind moderate --seed 10042
    python -m visualization.simulation_2d --algo q_learning --model models/<run_id>.npz --wind strong --seed 10042 \
        --save-gif demo.gif --save-trajectory traj.csv --no-window
    # side by side: two independent environments, same wind and seed
    python -m visualization.simulation_2d --algo q_learning --model A.npz --algo2 random --wind moderate --seed 10042 --save-gif cmp.gif

``--save-video x.mp4`` needs the optional ``imageio`` + ``imageio-ffmpeg`` packages; GIF needs only Pillow (a Matplotlib dependency).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from environment.lunar_lander import make_env
from environment.wind import WIND_LEVELS
from utils.io import ALL_ALGOS

MAIN, SIDE = 2, (1, 3)
ACTION_NAMES = {0: "noop", 1: "left engine", 2: "main engine", 3: "right engine"}


def _overlay(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame.copy())
    d = ImageDraw.Draw(img)
    y = 4
    for ln in lines:
        d.rectangle([2, y - 1, 8 + 6 * len(ln), y + 11], fill=(0, 0, 0))
        d.text((5, y), ln, fill=(255, 255, 255))
        y += 14
    return np.asarray(img)


class Episode:
    """One agent in one environment, advanced step by step (so two can be shown side by side)."""

    def __init__(self, label, agent, wind, seed, env_factory=make_env, render_mode="rgb_array"):
        from environment.outcome import classify_outcome
        self._classify = classify_outcome
        self.label, self.agent, self.seed = label, agent, seed
        self.env = env_factory(wind=wind, render_mode=render_mode)
        if hasattr(agent, "seed"):
            agent.seed(seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.ret, self.t, self.action = 0.0, 0, None
        self.done, self.outcome, self.traj = False, None, []
        self.last_frame = self.env.render()

    def step(self):
        if self.done:
            return self.last_frame
        self.action = int(self.agent.act(self.obs, deterministic=True))
        nxt, r, term, trunc, _ = self.env.step(self.action)
        self.traj.append({"step": self.t, "x": float(self.obs[0]), "y": float(self.obs[1]), "vx": float(self.obs[2]),
                          "vy": float(self.obs[3]), "angle": float(self.obs[4]), "action": self.action, "reward": float(r)})
        self.obs, self.ret, self.t = nxt, self.ret + float(r), self.t + 1
        if term or trunc:
            self.done, self.outcome = True, self._classify(nxt, term, trunc, self.env)
        self.last_frame = _overlay(self.env.render(), [
            f"{self.label}  seed {self.seed}", f"step {self.t}  return {self.ret:7.1f}",
            f"action: {ACTION_NAMES[self.action]}" + (f"  -> {self.outcome.upper()}" if self.done else "")])
        return self.last_frame


def run(episodes: list[Episode], max_frames=1000, window=False):
    """Advance all episodes together; finished ones keep showing their last frame."""
    frames = []
    for _ in range(max_frames):
        parts = [e.step() for e in episodes]
        h = min(p.shape[0] for p in parts)
        frames.append(np.concatenate([p[:h] for p in parts], axis=1))
        if all(e.done for e in episodes):
            break
    if window:
        import matplotlib.pyplot as plt
        plt.ion(); im = None
        for f in frames:
            im = plt.imshow(f) if im is None else im.set_data(f) or im
            plt.pause(0.01)
        plt.ioff(); plt.show()
    return frames


def save_gif(frames, path, fps=30):
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames[:: max(1, len(frames) // 600)]]  # keep GIFs small
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def save_video(frames, path, fps=30):
    import imageio.v2 as imageio  # optional dependency
    imageio.mimsave(path, frames, fps=fps)


def save_trajectory(traj, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(traj[0]))
        w.writeheader(); w.writerows(traj)


def main(argv=None):
    from evaluate import load_agent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", required=True, choices=ALL_ALGOS); ap.add_argument("--model")
    ap.add_argument("--algo2", choices=ALL_ALGOS, help="second agent for side-by-side"); ap.add_argument("--model2")
    ap.add_argument("--wind", default="none", choices=WIND_LEVELS); ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--save-gif"); ap.add_argument("--save-video"); ap.add_argument("--save-trajectory")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args(argv)
    eps = [Episode(a.algo, load_agent(a.algo, a.model)[0], a.wind, a.seed)]
    if a.algo2:
        eps.append(Episode(a.algo2, load_agent(a.algo2, a.model2)[0], a.wind, a.seed))
    frames = run(eps, window=not a.no_window)
    for e in eps:
        print(f"{e.label}: return {e.ret:.1f}, steps {e.t}, outcome {e.outcome}")
    if a.save_gif: save_gif(frames, a.save_gif)
    if a.save_video: save_video(frames, a.save_video)
    if a.save_trajectory: save_trajectory(eps[0].traj, a.save_trajectory)


if __name__ == "__main__":
    main()
