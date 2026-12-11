"""Read organized Person B artifacts; no RL training or simulator imports."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)
WINDS = ("none", "weak", "moderate", "strong")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def deep_runs(algo=None, root=ROOT):
    rows = []
    for p in sorted((Path(root) / "results/train").glob("*/meta.json")):
        m = read_json(p)
        if m.get("algorithm") not in ("dqn", "ppo") or m.get("status") != "complete":
            continue
        if algo and m["algorithm"] != algo:
            continue
        # Do not mix other budgets, tagged experiments or duplicate retries.
        if m.get("requested_steps") != 1_000_000 or m.get("tag") not in (None, ""):
            continue
        rows.append(m)
    return rows


def status_table(algo, root=ROOT):
    by_key = {(m["train_wind"], int(m["train_seed"])): m for m in deep_runs(algo, root)}
    rows = []
    for wind in ("none", "moderate"):
        for seed in SEEDS:
            m = by_key.get((wind, seed))
            rows.append(dict(algorithm=algo, train_wind=wind, train_seed=seed,
                status="complete" if m else "missing/incomplete",
                actual_env_steps=m.get("actual_env_steps") if m else None,
                model_exists=bool(m and (Path(root)/m["model_path"]).is_file()),
                best_val_return=m.get("best_val_return") if m else None))
    return pd.DataFrame(rows)


def read_evaluation(algo, source="legacy", root=ROOT):
    root = Path(root)
    filename = {"legacy":"legacy_60000_60099.csv", "shared":"shared_10000_10099.csv",
                "e4_old":"e4_60000_60099.csv"}[source]
    p = root / "results/eval/deep" / filename
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, keep_default_na=False)
    return df[df.algorithm.eq(algo)].copy()


def summarize(df):
    """Per-model first, then sample SD over independent training seeds."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    from utils.metrics import per_run_table, aggregate_over_seeds
    df = df.copy()
    df["checkpoint"] = df.run_id.map(lambda s: "best" if s.endswith("__best") else "final")
    keys = ["run_id", "algorithm", "train_seed", "train_wind", "bins", "eval_wind", "checkpoint"]
    per = per_run_table(df, group_cols=keys)
    learned = per[per.train_seed.astype(str).ne("")]
    if learned.empty:
        return per, pd.DataFrame()
    summary = aggregate_over_seeds(learned, ["algorithm","train_wind","checkpoint","eval_wind"],
        ["mean_return","success_rate","crash_rate","timeout_rate","out_of_bounds_rate","other_rate"])
    return per, summary


def training_validation(algo, root=ROOT):
    frames = []
    for m in deep_runs(algo, root):
        p = Path(root)/"results/train"/m["run_id"]/"validation.csv"
        df = pd.read_csv(p)
        df["train_seed"] = m["train_seed"]
        df["train_wind"] = m["train_wind"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
