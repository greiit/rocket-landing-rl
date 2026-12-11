"""LunarLander comparison dashboard. Same environment, policy and outcome criteria.

All telemetry is placed outside the original renderer. GIF requires Pillow;
MP4 requires imageio and imageio-ffmpeg. No model training is performed.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from environment.lunar_lander import make_env
from environment.wind import WIND_LEVELS, WIND_PRESETS
from utils.io import ALL_ALGOS

MAIN, SIDE = 2, (1, 3)
ACTION_NAMES = {0: 'Idle', 1: 'Left engine', 2: 'Main engine', 3: 'Right engine'}
NAMES = {'q_learning': 'Q-learning', 'sarsa': 'SARSA', 'monte_carlo': 'Monte Carlo',
         'random': 'Random baseline', 'heuristic': 'Heuristic', 'dqn': 'DQN', 'ppo': 'PPO'}
BG = '#0B1220'
PANEL = '#152033'
EDGE = '#293B53'
WHITE = '#F0F5FC'
MUTED = '#9DAFC5'
BLUE = '#79BDFF'
STATUS = {'success': ('LANDED', '#65E2AD'), 'crash': ('CRASH', '#FF8790'),
          'out_of_bounds': ('OUT OF BOUNDS', '#FFB66C'), 'timeout': ('TIMEOUT', '#F2CD70'),
          'other': ('OTHER', '#CDD5E0'), None: ('IN FLIGHT', '#79BDFF')}


@lru_cache(maxsize=32)
def _font(size, bold=False):
    for name in (('arialbd.ttf', 'DejaVuSans-Bold.ttf') if bold else ('arial.ttf', 'DejaVuSans.ttf')):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _dashboard(frame, ep):
    """Decorate the frame without covering any pixels of the simulation."""
    h, w = frame.shape[:2]
    # Keep the complete source frame, even for small test environments.
    w2 = max(w, 560)
    scale = w2 / w
    h2 = round(h * scale)
    header, footer = 92, 136
    canvas = Image.new('RGB', (w2, h2 + header + footer), BG)
    source = Image.fromarray(frame).convert('RGB')
    if w2 != w:
        source = source.resize((w2, h2), Image.Resampling.NEAREST)
    canvas.paste(source, (0, header))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, header-1, w2-1, header-1), fill=EDGE)
    d.rectangle((0, header+h2, w2-1, header+h2), fill=EDGE)
    d.text((16, 11), 'ROCKET LANDING / RL', font=_font(11, True), fill=BLUE)
    label = NAMES.get(ep.label, ep.label)
    d.text((16, 28), label, font=_font(25, True), fill=WHITE)
    preset = WIND_PRESETS[ep.wind]
    d.text((16, 61), f"Wind: {ep.wind.upper()}  |  Power {preset['wind_power']:g}  /  Turb. {preset['turbulence_power']:g}  |  Seed {ep.seed}", font=_font(13), fill=MUTED)
    status, col = STATUS.get(ep.outcome, (str(ep.outcome).upper(), MUTED))
    if not ep.done and ep.display_cutoff:
        status, col = 'DISPLAY LIMIT', '#F2CD70'
    pill = max(125, int(d.textlength(status, font=_font(13, True))) + 28)
    d.rounded_rectangle((w2-pill-16, 26, w2-16, 53), radius=8, fill=PANEL, outline=col, width=1)
    d.text((w2-pill-16+pill/2, 39), status, font=_font(13, True), fill=col, anchor='mm')
    y = header + h2
    pad, gap = 12, 8
    cw = (w2-2*pad-2*gap)//3
    cards = [('RETURN', f'{ep.ret:+.1f}', WHITE), ('STEPS', str(ep.t), WHITE),
             ('ACTION', ACTION_NAMES.get(ep.action, 'Ready'), BLUE)]
    for i, (name, value, color) in enumerate(cards):
        x = pad+i*(cw+gap)
        d.rounded_rectangle((x,y+10,x+cw,y+68), radius=9, fill=PANEL, outline=EDGE)
        d.text((x+10,y+17),name,font=_font(11,True),fill=MUTED)
        d.text((x+10,y+35),value,font=_font(20 if i<2 else 16,True),fill=color)
    # Normalised observations, not physical SI units.
    d.text((pad+2,y+81),f'POSITION   x {ep.obs[0]:+.3f}    y {ep.obs[1]:+.3f}',font=_font(14),fill=WHITE)
    d.text((pad+2,y+102),f'VELOCITY   vx {ep.obs[2]:+.3f}    vy {ep.obs[3]:+.3f}     |     ANGLE {np.degrees(ep.obs[4]):+.1f} deg',font=_font(13),fill=MUTED)
    return np.asarray(canvas).copy()


class Episode:
    """One independent environment; keep its terminal frame while peers continue."""
    def __init__(self, label, agent, wind, seed, env_factory=make_env, render_mode='rgb_array'):
        from environment.outcome import classify_outcome
        self._classify = classify_outcome
        self.label, self.agent, self.seed, self.wind = label, agent, seed, wind
        self.env = env_factory(wind=wind, render_mode=render_mode)
        if hasattr(agent, 'seed'):
            agent.seed(seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.ret, self.t, self.action = 0.0, 0, None
        self.done, self.outcome, self.traj = False, None, []
        self.display_cutoff = False
        self.last_frame = _dashboard(self.env.render(), self)

    def step(self):
        if self.done:
            return self.last_frame
        self.action = int(self.agent.act(self.obs, deterministic=True))
        nxt, r, term, trunc, _ = self.env.step(self.action)
        self.traj.append({'step': self.t, 'x': float(self.obs[0]), 'y': float(self.obs[1]),
                          'vx': float(self.obs[2]), 'vy': float(self.obs[3]),
                          'angle': float(self.obs[4]), 'action': self.action, 'reward': float(r)})
        self.obs, self.ret, self.t = nxt, self.ret + float(r), self.t + 1
        if term or trunc:
            self.done, self.outcome = True, self._classify(nxt, term, trunc, self.env)
        self.last_frame = _dashboard(self.env.render(), self)
        return self.last_frame


def run(episodes: list[Episode], max_frames=1000, window=False, final_hold=45, frame_stride=1, fps=25):
    """Advance every environment step. Frame sampling affects only saved playback."""
    if not episodes or min(max_frames, frame_stride, fps) < 1 or final_hold < 0:
        raise ValueError('Invalid episode or playback settings')
    def combine():
        parts = [e.last_frame for e in episodes]
        h = min(p.shape[0] for p in parts)
        return np.concatenate([p[:h] for p in parts], axis=1)
    frames = [combine()]
    for i in range(1, max_frames+1):
        for e in episodes:
            e.step()
        finished = all(e.done for e in episodes)
        if i == max_frames and not finished:
            for e in episodes:
                if not e.done:
                    e.display_cutoff = True
                    e.last_frame = _dashboard(e.env.render(), e)
        if i % frame_stride == 0 or finished or i == max_frames:
            frames.append(combine())
        if finished:
            break
    # Reuse the final array rather than allocating dozens of identical images.
    frames.extend([frames[-1]] * final_hold)
    if window:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(14, 7))
        im = ax.imshow(frames[0]); ax.axis('off'); fig.tight_layout(pad=0)
        for f in frames:
            if not plt.fignum_exists(fig.number):
                break
            im.set_data(f)
            plt.pause(1/fps)
        plt.ioff(); plt.show()
    return frames


def save_gif(frames, path, fps=25):
    """Keep the terminal frame and its full hold time, without duplicate arrays."""
    if not frames or fps < 1:
        raise ValueError('No frames or invalid fps')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    imgs, durations = [], []
    prev = None
    # Quantise each distinct frame once, and preserve total display duration.
    for f in frames:
        if f is prev:
            durations[-1] += round(1000/fps)
        else:
            imgs.append(Image.fromarray(f).quantize(colors=128))
            durations.append(round(1000/fps))
        prev = f
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=durations, loop=0, optimize=False, disposal=2)


def save_video(frames, path, fps=25):
    import imageio.v2 as imageio
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, macro_block_size=2) as writer:
        for f in frames:
            writer.append_data(f)


def save_trajectory(traj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['step', 'x', 'y', 'vx', 'vy', 'angle', 'action', 'reward']
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(traj)


def main(argv=None):
    from evaluate import load_agent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--algo', required=True, choices=ALL_ALGOS); ap.add_argument('--model')
    ap.add_argument('--algo2', choices=ALL_ALGOS); ap.add_argument('--model2')
    ap.add_argument('--wind', default='none', choices=WIND_LEVELS); ap.add_argument('--seed', type=int, default=10000)
    ap.add_argument('--save-gif'); ap.add_argument('--save-video'); ap.add_argument('--save-trajectory')
    ap.add_argument('--no-window', action='store_true')
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--final-hold', type=int, default=50, help='Number of playback frames to hold the ending')
    ap.add_argument('--frame-stride', type=int, default=2, help='Save every Nth frame; physics still runs every step')
    a = ap.parse_args(argv)
    eps = []
    try:
        eps.append(Episode(a.algo, load_agent(a.algo, a.model)[0], a.wind, a.seed))
        if a.algo2:
            eps.append(Episode(a.algo2, load_agent(a.algo2, a.model2)[0], a.wind, a.seed))
        frames = run(eps, window=not a.no_window, final_hold=a.final_hold, frame_stride=a.frame_stride, fps=a.fps)
        for e in eps:
            print(f'{e.label}: return {e.ret:.1f}, steps {e.t}, outcome {e.outcome or "unfinished"}')
        if a.save_gif: save_gif(frames, a.save_gif, fps=a.fps)
        if a.save_video: save_video(frames, a.save_video, fps=a.fps)
        if a.save_trajectory: save_trajectory(eps[0].traj, a.save_trajectory)
    finally:
        for e in eps:
            e.env.close()


if __name__ == '__main__':
    main()
