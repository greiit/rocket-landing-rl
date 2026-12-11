from moviepy import (
    VideoFileClip,
    TextClip,
    ColorClip,
    CompositeVideoClip,
    concatenate_videoclips,
)

from pathlib import Path

SIZE = (1200, 628)

clips = []


def add_title(text, duration=3):
    background = ColorClip(
        size=SIZE,
        color=(13, 20, 32),
        duration=duration
    )

    title = TextClip(
        text=text,
        font_size=38,
        color="white",
        method="caption",
        size=(1100, 200),
        text_align="center"
    ).with_duration(duration).with_position("center")

    clips.append(
        CompositeVideoClip([background, title])
    )


def add_gif(filename, title):
    path = Path("videos") / filename

    if not path.exists():
        print(f"Missing: {path}")
        return

    add_title(title)

    clip = VideoFileClip(str(path))
    clip = clip.resized(new_size=SIZE)

    clips.append(clip)


add_title(
    "Rocket Landing with Reinforcement Learning\n"
    "Aray Kumar & Rina Anuar\n"
    "KBTU | 2026",
    duration=5
)

add_gif(
    "ql_dashboard.gif",
    "Learned Policy vs Random Baseline"
)

add_gif(
    "ql_bins3_vs_bins7.gif",
    "E2: State Discretisation\n"
    "3 Bins vs 7 Bins"
)

add_gif(
    "ql_vs_dqn.gif",
    "Classical RL vs Deep RL\n"
    "Q-learning vs DQN"
)

add_gif(
    "dqn_vs_ppo.gif",
    "E3: Wind Robustness\n"
    "DQN vs PPO"
)

add_gif(
    "dqn_robust_comparison.gif",
    "E4: Robust Training\n"
    "Standard DQN vs Wind-trained DQN"
)

add_title(
    "7 Agents | 39 Trained Models\n"
    "11,000 Evaluation Episodes\n"
    "55 Automated Tests Passed",
    duration=5
)

final = concatenate_videoclips(clips, method="compose")

final.write_videofile(
    "videos/final_demonstration.mp4",
    fps=30,
    codec="libx264",
    audio=False,
    preset="medium",
    ffmpeg_params=["-pix_fmt", "yuv420p"]
)

final.close()

for clip in clips:
    clip.close()