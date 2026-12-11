"""Evaluate saved models with the repository classifier and common test seeds.
Never trains or changes the team's combined episodes.csv. Run after approval.
python -m tools.evaluate_deep_saved --algo dqn --train-wind none
"""
import argparse
from pathlib import Path
import pandas as pd
from tools.deep_artifacts import ROOT, deep_runs, WINDS, status_table, read_json
from utils.config import load_config, seed_range


def evaluate_existing(algo, train_winds=("none", "moderate"), best=False, baselines=False, root=ROOT):
    from evaluate import evaluate_model
    root = Path(root)
    cfg = load_config(root / "configs/default.yaml")
    seeds = seed_range(cfg["protocol"]["test_seeds"])
    if seeds != list(range(10000,10100)):
        raise ValueError("Shared seed range changed; choose a new explicitly named output file.")
    out = root / "results/eval/deep/shared_10000_10099.csv"
    runs = [m for m in deep_runs(algo,root) if m["train_wind"] in train_winds]
    if not runs:
        print("No complete matching runs."); return out
    if out.exists():
        existing = pd.read_csv(out,keep_default_na=False)
        if existing.duplicated(["run_id","eval_wind","eval_seed"]).any():
            raise ValueError("Duplicate evaluation keys; inspect the CSV before proceeding.")
        for _,g in existing.groupby(["run_id","eval_wind"]):
            if len(g)!=len(seeds) or set(g.eval_seed.astype(int))!=set(seeds):
                raise ValueError("Incomplete or different cached evaluation group. Preserve it and review before continuing.")
    for m in runs:
        for checkpoint in (["final","best"] if best else ["final"]):
            path = root/m["model_path" if checkpoint=="final" else "best_model_path"]
            if not path.is_file():
                print("Missing model, skipping:",path); continue
            sidecar = read_json(path.with_suffix(".json"))["extra"]
            expected = m["run_id"] + ("__best" if checkpoint=="best" else "")
            assert sidecar["run_id"] == expected
            for wind in WINDS:
                evaluate_model(algo,path,wind,seeds,out_path=out)
    if baselines:
        for b in ("random","heuristic"):
            for wind in WINDS:
                evaluate_model(b,None,wind,seeds,out_path=out)
    print("Separate shared-seed evaluation:",out)
    print("Deep learners used 1M requested steps; tabular default is",cfg["protocol"]["main_steps"])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo",choices=("dqn","ppo"),required=True)
    p.add_argument("--train-wind",choices=("none","moderate","both"),default="both")
    p.add_argument("--best",action="store_true")
    p.add_argument("--baselines",action="store_true")
    a=p.parse_args()
    evaluate_existing(a.algo,("none","moderate") if a.train_wind=="both" else (a.train_wind,),a.best,a.baselines)

if __name__=="__main__": main()
