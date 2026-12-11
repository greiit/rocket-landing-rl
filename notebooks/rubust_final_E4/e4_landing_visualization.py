# Landing demonstrations: works at the end of either E4 notebook.
# Run after the E4 evaluation cell has completed. No training is performed.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from IPython.display import display, Image
from stable_baselines3 import DQN, PPO

DEMO_TRAIN_WIND = "moderate"  # Change to "none" for the standard agents.
DEMO_CHECKPOINT = "final"    # Change to "best" if RUN_BEST=True.
DEMO_WINDS = ["none", "moderate", "strong"]
DEMO_OUTCOMES = ["success", "crash"]

assert DEMO_TRAIN_WIND in ["none", "moderate"]
assert DEMO_CHECKPOINT in checkpoints, "Choose an evaluated checkpoint."
assert len(test) > 0, "Run E4 evaluation first."
algorithm_names = test["algorithm"].unique()
assert len(algorithm_names) == 1 and algorithm_names[0] in ["dqn", "ppo"]
ModelClass = {"dqn": DQN, "ppo": PPO}[algorithm_names[0]]
demo_runs = robust_runs if DEMO_TRAIN_WIND == "moderate" else standard_runs
DEMO_DIR = OUT / "landing_demos" / (DEMO_TRAIN_WIND + "_trained_" + DEMO_CHECKPOINT)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

# Reuse actual evaluation outcomes to select candidate seeds.
candidates = test[(test.train_wind == DEMO_TRAIN_WIND) &
                  (test.checkpoint == DEMO_CHECKPOINT)].copy()
models = {}
examples = {}
demo_rows = []
colors = {"success": "forestgreen", "crash": "crimson"}
state_columns = ["x", "y", "vx", "vy", "angle", "omega", "left", "right"]

def replay_landing(model, wind, seed):
    env = make_env(wind, render_mode="rgb_array")
    try:
        obs, _ = env.reset(seed=int(seed))
        pad = helipad_range(env)
        trajectory = [obs.copy()]
        frames = [PILImage.fromarray(env.render()).resize((600, 400))]
        total = 0.0
        terminated = truncated = False
        for t in range(1, MAX_STEPS + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
            total += float(reward)
            trajectory.append(obs.copy())
            if t % 4 == 0 or terminated or truncated:
                frames.append(PILImage.fromarray(env.render()).resize((600, 400)))
            if terminated or truncated:
                break
        assert terminated or truncated, "Expected environment TimeLimit"
        outcome = classify_outcome(obs, terminated, truncated, env)
        fps = env.metadata.get("render_fps", 50)
        return dict(outcome=outcome, reward=total, steps=t,
                    trajectory=np.array(trajectory), frames=frames,
                    pad=pad, duration=max(20, round(4000 / fps)))
    finally:
        env.close()

for wind in DEMO_WINDS:
    for outcome in DEMO_OUTCOMES:
        rows = candidates[(candidates.eval_wind == wind) &
                          (candidates.outcome == outcome)].sort_values(["train_seed", "eval_seed"])
        for row in rows.itertuples(index=False):
            seed = int(row.train_seed)
            if seed not in models:
                models[seed] = ModelClass.load(str(demo_runs[seed] / f"{DEMO_CHECKPOINT}.zip"), device="cpu")
            result = replay_landing(models[seed], wind, int(row.eval_seed))
            if result["outcome"] != outcome:
                print(f"Replay changed outcome: {wind}, train={seed}, test={row.eval_seed}; trying another.")
                continue
            # Save only genuine replayed success/crash examples.
            name = f"{wind}_{outcome}"
            gif = DEMO_DIR / f"{name}.gif"
            frames = result.pop("frames")
            frames[0].save(gif, save_all=True, append_images=frames[1:],
                           duration=result["duration"], loop=0)
            del frames
            tr = result["trajectory"]
            pd.DataFrame(tr, columns=state_columns).to_csv(DEMO_DIR / f"{name}_trajectory.csv", index=False)
            record = dict(algorithm=algorithm_names[0], train_wind=DEMO_TRAIN_WIND,
                          checkpoint=DEMO_CHECKPOINT, eval_wind=wind, outcome=outcome,
                          train_seed=seed, eval_seed=int(row.eval_seed),
                          reward=result["reward"], steps=result["steps"],
                          recorded_reward=float(row.episode_return))
            demo_rows.append(record)
            examples[(wind, outcome)] = {**result, **record}
            print(f"{ModelClass.__name__} | {wind} wind | {outcome.upper()} | "
                  f"R={result['reward']:.2f} | train seed={seed} | test seed={row.eval_seed}")
            display(Image(filename=str(gif)))
            break
        if (wind, outcome) not in examples:
            print(f"No verified {outcome} example for {wind} wind in this evaluated group.")

# Individual trajectories and a common-axis 2 x 3 comparison.
def plot_demo_trajectory(ax, result):
    tr = result["trajectory"]
    outcome = result["outcome"]
    lo, hi = result["pad"]
    ax.axvspan(lo, hi, color="forestgreen", alpha=0.07)
    ax.plot([lo, hi], [0, 0], "k-", lw=3, label="Pad x / y=0 reference")
    ax.plot(tr[:, 0], tr[:, 1], color=colors[outcome], lw=2, label=outcome.capitalize())
    ax.scatter(tr[0, 0], tr[0, 1], c="royalblue", s=45, label="Start", zorder=4)
    ax.scatter(tr[-1, 0], tr[-1, 1], c=colors[outcome], s=110,
               marker="*" if outcome == "success" else "X", label="End", zorder=5)
    ax.set_xlabel("Normalized x")
    ax.set_ylabel("Normalized y")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title(f"{result['eval_wind'].capitalize()} wind: {outcome}\n"
                 f"R={result['reward']:.1f} | steps={result['steps']}\n"
                 f"Seeds: {result['train_seed']} / {result['eval_seed']}")

for (wind, outcome), result in examples.items():
    fig, ax = plt.subplots(figsize=(6, 5))
    plot_demo_trajectory(ax, result)
    fig.tight_layout()
    fig.savefig(DEMO_DIR / f"{wind}_{outcome}.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True, sharey=True)
for i, outcome in enumerate(DEMO_OUTCOMES):
    for j, wind in enumerate(DEMO_WINDS):
        ax = axes[i, j]
        if (wind, outcome) in examples:
            plot_demo_trajectory(ax, examples[(wind, outcome)])
        else:
            ax.set_title(f"{wind.capitalize()} wind: {outcome}")
            ax.text(0.5, 0.5, "No verified example", ha="center", va="center", transform=ax.transAxes)
fig.suptitle(f"{ModelClass.__name__}: {DEMO_TRAIN_WIND}-trained, {DEMO_CHECKPOINT} checkpoint\n"
             "Successful landings vs crashes (selected examples)", fontsize=16)
fig.tight_layout()
fig.savefig(DEMO_DIR / "success_vs_crash.png", dpi=250, bbox_inches="tight")
plt.show()
plt.close(fig)

demo_table = pd.DataFrame(demo_rows, columns=["algorithm", "train_wind", "checkpoint", "eval_wind",
    "outcome", "train_seed", "eval_seed", "reward", "steps", "recorded_reward"])
demo_table.to_csv(DEMO_DIR / "landing_demonstrations.csv", index=False)
display(demo_table.round(2))
print("Saved GIFs, plots and table:", DEMO_DIR.resolve())
