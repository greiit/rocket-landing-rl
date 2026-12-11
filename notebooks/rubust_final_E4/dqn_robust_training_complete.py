# %% [markdown]
# # 09 | E4 — DQN robust training
# **Participant B · Autonomous Rocket Landing**
# 
# Research question: Does training with moderate wind improve landing success under unseen wind, and is there a trade-off in no wind?
# 
# This notebook uses the frozen winner and the three no-wind checkpoints already saved by `06_dqn_fast_tuning.ipynb`. It trains three new DQN models from scratch, with moderate wind as the only intended training-setting change. It does not rerun hyperparameter screening or no-wind training.
# 
# Place this notebook in `rocket-landing-rl/notebooks/`, keeping the existing `dqn_fast_tuning_results/` folder. Run All in your working RL kernel. The old outputs are read-only. No project Python imports are required. The code reuses the repository's exact outcome classifier and evaluates **both** groups again on the same test seeds. This ensures a common success definition even if the fast-tuning classifier differs near pad boundaries.
# 
# Project plan §9 E4 requires final checkpoints as the primary comparison; validation-selected best checkpoints are a separate secondary comparison. The original fast-tuning test seeds (60000–60099) are already inspected, so this is an extension on that fixed test set, not a newly blind test. Use a fresh agreed set for confirmatory claims if the team changes the protocol.
# 
# The uploaded run selected `C_zoo_light` (learning rate 0.00063, 128-unit hidden layers). This notebook reads the saved winner rather than hardcoding hyperparameters. E4 is a controlled extension of that tuned DQN, not a repeat of the older original-DQN E4.
# 
# **Restart safety:** Before Run All, stop any old notebook kernels training the same experiment. `RESTART_INCOMPLETE=True` automatically moves interrupted runs into `moderate/_incomplete_runs/`, preserving their logs and checkpoints, and starts that seed again from zero. Complete matching runs are reused. This is a restart, not exact continuation. The existing no-wind models and experiment protocol are unchanged. Never run two instances of the same experiment concurrently.

# %% [markdown]
# ## 1. Imports and dependencies
# Use the same Python environment as the saved DQN experiment. If dependencies are missing, this cell installs them.

# %%
import sys
import subprocess
import importlib.util

packages={"gymnasium":"gymnasium[box2d]==1.4.0",
          "stable_baselines3":"stable-baselines3==2.9.2",
          "numpy":"numpy", "pandas":"pandas", "matplotlib":"matplotlib",
          "PIL":"pillow", "IPython":"ipython"}
for module,package in packages.items():
    if importlib.util.find_spec(module) is None:
        if module=="gymnasium":
            subprocess.check_call([sys.executable,"-m","pip","install","swig"])
        subprocess.check_call([sys.executable,"-m","pip","install",package])
if any(importlib.util.find_spec(m) is None for m in ["Box2D","pygame"]):
    subprocess.check_call([sys.executable,"-m","pip","install","swig"])
    subprocess.check_call([sys.executable,"-m","pip","install","gymnasium[box2d]"])
print("Dependencies ready")

# %%
import os
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from types import SimpleNamespace
import json
import hashlib
import math
from copy import deepcopy
import time
import random
import shutil
import platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from gymnasium.envs.box2d.lunar_lander import heuristic
from IPython.display import display, Image
from PIL import Image as PILImage

torch.set_num_threads(1)
versions={"python":platform.python_version(),"platform":platform.platform()}
for package in ["gymnasium","stable-baselines3","torch","numpy","pandas","matplotlib","Box2D","pygame"]:
    try:
        versions[package]=version(package)
    except PackageNotFoundError:
        versions[package]=None
display(pd.Series(versions,name="Runtime version"))
if versions["gymnasium"]!="1.4.0" or versions["stable-baselines3"]!="2.9.2":
    print("Note: versions differ from the original experiment; record and report this.")

# %% [markdown]
# ## 2. Load the saved no-wind experiment and freeze E4 settings
# The path below is taken from the uploaded archive. The code checks the training metadata for all three seeds and the saved model hashes before running.

# %%
RUN_BEST=True     # Secondary comparison; False to evaluate final checkpoints only.
# Stop any other kernel running this experiment before enabling automatic restart.
RESTART_INCOMPLETE=True  # Preserve unfinished runs and start the affected seed again.
TEST_SEED_START=60000
N_TEST=100
TRAIN_WIND="moderate"
winds=["none","weak","moderate","strong"]

# Find the saved fast-tuning results from the current folder or an ancestor.
REL = Path("dqn_fast_tuning_results/full_5240fa73e1a4")

# Optional: set this to the absolute full_* folder if automatic search fails.
MANUAL_BASE_RUN = None

candidates = []
if MANUAL_BASE_RUN is not None:
    candidates.append(Path(MANUAL_BASE_RUN).expanduser())

for folder in [Path.cwd(), *Path.cwd().parents]:
    candidates.extend([folder / REL, folder / "notebooks" / REL])

candidates = list(dict.fromkeys(p.resolve() for p in candidates))

BASE_RUN = next(
    (p for p in candidates
     if (p / "selected_configuration.json").is_file()
     and (p / "protocol.json").is_file()),
    None
)

if BASE_RUN is None:
    searched = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "DQN fast-tuning results not found. "
        "Set MANUAL_BASE_RUN to the saved full_* directory.\n"
        f"Working directory: {Path.cwd()}\n"
        f"Searched:\n{searched}"
    )

BASE_RUN = BASE_RUN.resolve()
print("Working directory:", Path.cwd())
print("DQN saved results found:", BASE_RUN)

base_protocol=json.loads((BASE_RUN/"protocol.json").read_text())
selected=json.loads((BASE_RUN/"selected_configuration.json").read_text())
winner=selected["winner"]
params=selected["confirmation_params"]
assert base_protocol.get("algorithm","dqn")=="dqn" and not base_protocol["quick"]
assert {"buffer_size","train_freq","exploration_fraction"} <= set(params)
assert base_protocol["train_wind"]=="none"
assert base_protocol["configs"][winner]==params
main_seeds=base_protocol["main_seeds"]
assert main_seeds==[42,123,2026]
CONFIRM_STEPS=base_protocol["confirm_steps"]
CONFIRM_INTERVAL=base_protocol["confirm_interval"]
val_seeds=base_protocol["validation_seeds"]
test_seeds=list(range(TEST_SEED_START,TEST_SEED_START+N_TEST))
assert not set(test_seeds)&set(main_seeds+val_seeds+base_protocol["screen_seeds"]+base_protocol["selection_seeds"])
WIND_PRESETS=base_protocol["wind_presets"]
MAX_STEPS=base_protocol["max_steps"]
checkpoints=["final","best"] if RUN_BEST else ["final"]

def get_params(name,steps):
    assert name==winner
    return deepcopy(params)

def validation_schedule(steps,interval):
    return sorted(set(list(range(interval,steps,interval))+[steps]))

assert CONFIRM_STEPS % params["train_freq"] == 0
assert CONFIRM_INTERVAL % params["train_freq"] == 0

def sha256_file(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

standard_runs={}
model_hashes={}
for seed in main_seeds:
    folder=BASE_RUN/"confirm"/f"{winner}__seed{seed}"
    m=json.loads((folder/"meta.json").read_text())
    c=m["config"]
    assert m["status"]=="complete"
    assert c["train_seed"]==seed and c["train_wind"]=="none"
    assert c["params"]==params and c["steps"]==CONFIRM_STEPS
    assert c["validation_seeds"]==val_seeds
    assert c["validation_interval"]==CONFIRM_INTERVAL
    old_validation=pd.read_csv(folder/"validation.csv")
    assert sorted(old_validation.env_steps.unique().tolist())==validation_schedule(CONFIRM_STEPS,CONFIRM_INTERVAL)
    assert all(len(g)==len(val_seeds) and set(g.eval_seed)==set(val_seeds)
               for _,g in old_validation.groupby("env_steps"))
    assert (folder/"episodes.csv").is_file()
    assert (folder/"sb3"/"progress.csv").is_file()
    assert m["actual_env_steps"]==CONFIRM_STEPS
    for checkpoint in ["final","best"]:
        model_hashes[f"{seed}_{checkpoint}"]=sha256_file(folder/f"{checkpoint}.zip")
    standard_runs[seed]=folder

# Matching simulator and SB3 versions are essential for the intended comparison.
for package in ["gymnasium","stable-baselines3","Box2D"]:
    assert versions[package]==base_protocol["versions"][package], f"Use matching {package} version."
for package in ["torch","numpy","python","platform"]:
    if versions[package]!=base_protocol["versions"][package]:
        print(f"NOTE: {package} differs from standard training; report this limitation.")

# Separate training cache (independent of whether best evaluation is enabled).
train_protocol=dict(algorithm="dqn",code_version="dqn_e4_v1",source_protocol=selected["protocol_key"],source_model_hashes=model_hashes,
                    winner=winner,params=params,requested_steps=CONFIRM_STEPS,
                    actual_steps=CONFIRM_STEPS,train_seeds=main_seeds,
                    validation_seeds=val_seeds,validation_interval=CONFIRM_INTERVAL,
                    wind_presets=WIND_PRESETS,train_wind=TRAIN_WIND,max_steps=MAX_STEPS,
                    classifier="repository_outcome_v1",versions=versions)
key=hashlib.sha256(json.dumps(train_protocol,sort_keys=True).encode()).hexdigest()[:12]
ROOT=BASE_RUN.parent.parent/"dqn_e4_results"/("full_"+key)
ROOT.mkdir(parents=True,exist_ok=True)

def dump_json(data,path):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(path)

if (ROOT/"protocol.json").exists():
    assert json.loads((ROOT/"protocol.json").read_text())==train_protocol
else:
    dump_json(train_protocol,ROOT/"protocol.json")

OUT=ROOT/f"test_{TEST_SEED_START}_{TEST_SEED_START+N_TEST-1}_{'both' if RUN_BEST else 'final'}"
OUT.mkdir(exist_ok=True)
FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
def show_plot(name):
    plt.tight_layout()
    plt.savefig(FIG/(name+".png"),dpi=200,bbox_inches="tight")
    plt.show()
    plt.close()

print("Winner:",winner,"| steps per seed:",CONFIRM_STEPS)
print("Train seeds:",main_seeds,"| test seeds:",test_seeds[0],test_seeds[-1])
print("E4 output:",ROOT)
display(pd.Series(params,name="Frozen hyperparameters"))
display(pd.DataFrame(WIND_PRESETS,index=["wind_power","turbulence_power"]).T)

# %% [markdown]
# ## 3. Environment and identical outcome classification
# Copied the environment and rollout code from the working fast DQN notebook, with the exact shared `environment/outcome.py` classifier from the uploaded repository. The original reward remains unchanged.

# %%
def make_env(wind="none",render_mode=None,limit=MAX_STEPS):
    power,turbulence=WIND_PRESETS[wind]
    return gym.make("LunarLander-v3",continuous=False,gravity=-10.0,
                    enable_wind=(wind!="none"),wind_power=power,
                    turbulence_power=turbulence,render_mode=render_mode,
                    max_episode_steps=limit)



OUTCOMES = ("success", "crash", "out_of_bounds", "timeout", "other")

# Geometry of LunarLander (gymnasium/envs/box2d/lunar_lander.py): VIEWPORT_W / SCALE = 600 / 30
_WORLD_W = 600 / 30.0
# default pad: chunk_x[CHUNKS // 2 - 1] .. chunk_x[CHUNKS // 2 + 1] -> x in [8, 12] -> [-0.2, 0.2]
_DEFAULT_PAD = (-0.2, 0.2)


def helipad_range(env) -> tuple[float, float]:
    """Landing pad as a range of the *normalised* x observation."""
    u = getattr(env, "unwrapped", env)
    x1 = getattr(u, "helipad_x1", None)
    x2 = getattr(u, "helipad_x2", None)
    if x1 is None or x2 is None:
        return _DEFAULT_PAD
    half = _WORLD_W / 2.0
    return (float(x1) - half) / half, (float(x2) - half) / half


def classify_outcome(obs, terminated: bool, truncated: bool, env) -> str:
    """Classify the end of an episode. ``obs`` is the *last* observation returned by ``step``."""
    u = getattr(env, "unwrapped", env)
    obs = np.asarray(obs, dtype=np.float64)

    if terminated and bool(getattr(u, "game_over", False)):
        return "crash"
    if terminated and abs(obs[0]) >= 1.0:
        return "out_of_bounds"
    if terminated:
        lander = getattr(u, "lander", None)
        at_rest = lander is not None and not bool(lander.awake)
        legs = obs[6] > 0.5 and obs[7] > 0.5
        lo, hi = helipad_range(env)
        on_pad = lo <= obs[0] <= hi
        if at_rest and legs and on_pad:
            return "success"
        return "other"
    if truncated:
        return "timeout"
    return "other"  # episode not finished; callers should not classify unfinished episodes

def model_action(model,env,obs,rng):
    a,_=model.predict(obs,deterministic=True)
    return int(np.asarray(a).item())


def run_episode(policy,env,seed):
    rng=np.random.default_rng(seed+900000)
    obs,_=env.reset(seed=int(seed))
    R=0.0
    main=0
    side=0
    for t in range(MAX_STEPS):
        a=int(policy(env,obs,rng))
        obs,r,terminated,truncated,_=env.step(a)
        R+=r
        main+=int(a==2)
        side+=int(a in [1,3])
        if terminated or truncated:
            break
    assert terminated or truncated, "Expected environment TimeLimit"
    outcome=classify_outcome(obs,terminated,truncated,env)
    return dict(eval_seed=int(seed),episode_return=float(R),episode_length=t+1,
                outcome=outcome,main_engine_steps=main,side_engine_steps=side,
                final_x=float(obs[0]),final_y=float(obs[1]),final_angle=float(obs[4]))


def evaluate(policy,wind,episode_seeds):
    env=make_env(wind)
    try:
        rows=[]
        for seed in episode_seeds:
            rows.append(run_episode(policy,env,seed))
    finally:
        env.close()
    return pd.DataFrame(rows)


def evaluate_model(model,wind,episode_seeds):
    return evaluate(lambda env,obs,rng:model_action(model,env,obs,rng),wind,episode_seeds)


def metrics(data):
    return dict(mean_return=float(data.episode_return.mean()),
                success_rate=float(100*(data.outcome=="success").mean()),
                crash_rate=float(100*(data.outcome=="crash").mean()),
                timeout_rate=float(100*(data.outcome=="timeout").mean()),
                out_of_bounds_rate=float(100*(data.outcome=="out_of_bounds").mean()),
                other_rate=float(100*(data.outcome=="other").mean()),
                mean_length=float(data.episode_length.mean()),
                main_engine_steps=float(data.main_engine_steps.mean()),
                side_engine_steps=float(data.side_engine_steps.mean()))

# %%
# A small environment and classifier check before long training.
for wind in winds:
    env=make_env(wind)
    try:
        obs,_=env.reset(seed=42)
        assert obs.shape==(8,) and env.action_space.n==4
        obs,r,terminated,truncated,_=env.step(0)
        assert np.isfinite(obs).all() and np.isfinite(r)
    finally:
        env.close()
raw=SimpleNamespace(game_over=False,helipad_x1=8,helipad_x2=12,
                    lander=SimpleNamespace(awake=False))
s=np.array([0.,0.,0.,0.,0.,0.,1.,1.])
assert classify_outcome(s,True,False,raw)=="success"
s[0]=0.5
assert classify_outcome(s,True,False,raw)=="other"
raw.game_over=True
assert classify_outcome(s,True,False,raw)=="crash"
assert classify_outcome(s,False,True,raw)=="timeout"
print("Environment checks passed")

# %% [markdown]
# ## 4. DQN training functions
# The original fast DQN callback validates every 50,000 environment steps after the preceding gradient updates and selects the checkpoint with the highest mean validation return. The moderate-wind models use the same DQN training settings, with moderate wind also used for validation. The final checkpoints are the primary E4 comparison.

# %%
class TrainingCallback(BaseCallback):
    def __init__(self,folder,interval,validation_seeds):
        super().__init__()
        self.folder=Path(folder)
        self.interval=interval
        self.val_seeds=list(validation_seeds)
        self.next_eval=interval
        self.last_eval=-1
        self.best_return=-np.inf
        self.best_step=None
        self.episodes=[]
        self.validation=[]
        self.validation_seconds=0.0

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                ep=info["episode"]
                eps=1.0 if self.num_timesteps<=self.model.learning_starts else self.model.exploration_rate
                self.episodes.append(dict(episode=len(self.episodes)+1,env_steps=self.num_timesteps,
                                          episode_return=ep["r"],episode_length=ep["l"],epsilon=eps))
        return True

    def validate(self):
        start=time.perf_counter()
        step=int(self.num_timesteps)
        data=evaluate_model(self.model,TRAIN_WIND,self.val_seeds)
        data["env_steps"]=step
        self.validation.append(data)
        m=metrics(data)
        if m["mean_return"]>self.best_return:
            self.best_return=m["mean_return"]
            self.best_step=step
            self.model.save(str(self.folder/"best.zip"))
        pd.concat(self.validation,ignore_index=True).to_csv(self.folder/"validation.csv",index=False)
        pd.DataFrame(self.episodes).to_csv(self.folder/"episodes.csv",index=False)
        self.last_eval=step
        while self.next_eval<=step:
            self.next_eval+=self.interval
        self.validation_seconds+=time.perf_counter()-start
        print(f"{self.folder.name} | step {step:,} | val return {m['mean_return']:.1f} | success {m['success_rate']:.1f}%",flush=True)

    def _on_rollout_start(self):
        # The previous rollout has already been optimized.
        if self.num_timesteps>=self.next_eval:
            self.validate()

    def _on_training_end(self):
        if self.last_eval!=self.num_timesteps:
            self.validate()

# %%
def prepare_run_folder(folder, run_config):
    """Reuse a complete matching run or archive an unfinished one safely."""
    from datetime import datetime
    from uuid import uuid4

    folder = Path(folder)
    required = ["best.zip", "final.zip", "episodes.csv",
                "validation.csv", "sb3/progress.csv"]
    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(folder)

    if folder.is_dir() and any(folder.iterdir()):
        meta_path = folder / "meta.json"
        old = {}
        if meta_path.is_file():
            try:
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(old, dict):
                    old = {}
            except (json.JSONDecodeError, UnicodeDecodeError):
                print(f"Unreadable metadata in {folder.name}; preserving the old folder.", flush=True)

        if old.get("status") == "complete":
            if old.get("config") != run_config:
                raise RuntimeError(
                    f"Completed run has a different configuration: {folder}. "
                    "It has been preserved; use the matching experiment settings."
                )
            if all((folder / f).is_file() for f in required):
                print(folder.name, "already complete; reusing saved run", flush=True)
                return True

        if not RESTART_INCOMPLETE:
            raise RuntimeError(
                f"Unfinished run: {folder}. Stop any other training kernel, "
                "then set RESTART_INCOMPLETE=True and rerun."
            )

        # Never delete a partial run. Move it into a separate backup directory.
        # Run only after stopping all older kernels that could be writing here.
        archive_dir = folder.parent / "_incomplete_runs"
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = archive_dir / f"{folder.name}__{stamp}_{uuid4().hex[:8]}"
        folder.rename(backup)
        print(f"Preserved incomplete run: {backup}", flush=True)
        print(f"Restarting {folder.name} from zero; no partial model is treated as final.", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    return False

def train_model(name,seed,steps,interval,stage):
    p=get_params(name,steps)
    assert steps%p["train_freq"]==0 and interval%p["train_freq"]==0
    folder=ROOT/stage/f"{name}__seed{seed}"
    meta_path=folder/"meta.json"
    run_config=dict(configuration=name,train_seed=int(seed),steps=int(steps),
                    validation_interval=interval,validation_seeds=val_seeds,
                    train_wind=TRAIN_WIND,params=p,versions=versions)
    if prepare_run_folder(folder, run_config):
        return folder
    dump_json({"status":"running","config":run_config},meta_path)
    print(f"Training {folder.name} | {TRAIN_WIND} wind | requested {steps:,} steps", flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    p=p.copy()
    arch=p.pop("net_arch")
    env=Monitor(make_env(TRAIN_WIND))
    logger=None
    try:
        model=DQN("MlpPolicy",env,seed=seed,device="cpu",verbose=0,
                  policy_kwargs=dict(net_arch=arch),**p)
        logger=configure(str(folder/"sb3"),["csv"])
        model.set_logger(logger)
        callback=TrainingCallback(folder,interval,val_seeds)
        start=time.perf_counter()
        model.learn(total_timesteps=steps,callback=callback,log_interval=4)
        elapsed=time.perf_counter()-start
        model.logger.record("time/total_timesteps",model.num_timesteps)
        model.logger.dump(step=model.num_timesteps)
        assert model.num_timesteps==steps
        assert [int(d.env_steps.iloc[0]) for d in callback.validation]==validation_schedule(steps,interval)
        model.save(str(folder/"final.zip"))
        pd.DataFrame(callback.episodes).to_csv(folder/"episodes.csv",index=False)
        meta=dict(status="complete",config=run_config,actual_env_steps=int(model.num_timesteps),
                  gradient_updates=int(getattr(model,"_n_updates",-1)),
                  episodes=len(callback.episodes),best_val_step=callback.best_step,
                  best_val_return=float(callback.best_return),
                  train_seconds=elapsed-callback.validation_seconds,
                  validation_seconds=callback.validation_seconds)
        dump_json(meta,meta_path)
    finally:
        if logger is not None: logger.close()
        env.close()
    return folder

# %% [markdown]
# ## 5. Train only three new wind-trained DQN agents
# This is the only new training. Each starts from fresh random weights and receives the same requested budget as its no-wind counterpart. Completed runs with matching metadata are reused automatically. If a run was interrupted, preserve or rename just that incomplete run directory before restarting, as indicated by the error message.

# %%
robust_runs={}
training_rows=[]
for seed in main_seeds:
    robust_runs[seed]=train_model(winner,seed,CONFIRM_STEPS,CONFIRM_INTERVAL,"moderate")
    for wind,folder in [("none",standard_runs[seed]),("moderate",robust_runs[seed])]:
        m=json.loads((folder/"meta.json").read_text())
        assert m["actual_env_steps"]==CONFIRM_STEPS
        training_rows.append(dict(train_seed=seed,train_wind=wind,
            **{k:m[k] for k in ["actual_env_steps","gradient_updates","episodes","best_val_step","best_val_return","train_seconds"]}))
training=pd.DataFrame(training_rows)
training.to_csv(ROOT/"training_summary.csv",index=False)
display(training.round(2))

# %% [markdown]
# ## 6. Evaluate both groups with the exact same classifier
# No learning occurs. Each model is tested on every wind condition with 100 identical seed IDs. Per-model/wind results are cached independently; reruns skip completed evaluations. Final and best are reported separately. Set RUN_BEST=False at the beginning if you need only the official final-checkpoint comparison.

# %%
def eval_group(folder,train_wind,seed,checkpoint,wind):
    path=folder/f"{checkpoint}.zip"
    fingerprint=sha256_file(path)[:16]
    cache=OUT/f"{train_wind}__seed{seed}__{checkpoint}__{wind}__{fingerprint}.csv"
    if cache.exists():
        data=pd.read_csv(cache)
        assert len(data)==N_TEST and set(data.eval_seed)==set(test_seeds)
        assert not data.eval_seed.duplicated().any()
        assert set(data.train_wind)=={train_wind} and set(data.eval_wind)=={wind}
        assert set(data.train_seed)=={seed} and set(data.checkpoint)=={checkpoint}
        assert set(data.configuration)=={winner}
        return data
    model=DQN.load(str(path),device="cpu")
    data=evaluate_model(model,wind,test_seeds)
    data["algorithm"]="dqn"
    data["configuration"]=winner
    data["train_wind"]=train_wind
    data["train_seed"]=seed
    data["checkpoint"]=checkpoint
    data["eval_wind"]=wind
    tmp=cache.with_suffix(".tmp")
    data.to_csv(tmp,index=False)
    tmp.replace(cache)
    m=metrics(data)
    print(f"train={train_wind} seed={seed} {checkpoint} test={wind}: "
          f"return={m['mean_return']:.2f}, success={m['success_rate']:.1f}%",flush=True)
    return data

rows=[]
for train_wind,runs in [("none",standard_runs),("moderate",robust_runs)]:
    for seed in main_seeds:
        for checkpoint in checkpoints:
            for wind in winds:
                rows.append(eval_group(runs[seed],train_wind,seed,checkpoint,wind))
test=pd.concat(rows,ignore_index=True)
keys=["train_wind","train_seed","checkpoint","eval_wind"]
assert len(test)==2*len(main_seeds)*len(checkpoints)*len(winds)*N_TEST
assert not test.duplicated(keys+["eval_seed"]).any()
test.to_csv(OUT/"e4_episodes.csv",index=False)
print("Evaluation episodes:",len(test))

# %% [markdown]
# ## 7. Summary tables: mean ± sample SD across training seeds
# Compute metrics within each 100-episode group first. The paired differences are calculated seed by seed (moderate-trained minus no-wind-trained); the SD is over those three paired differences. Percent-rate differences are percentage points.

# %%
def summarize_e4(test):
    rows=[]
    for key,d in test.groupby(keys):
        assert len(d)==N_TEST and set(d.eval_seed)==set(test_seeds)
        row=dict(zip(keys,key))
        row.update(metrics(d))
        assert np.isclose(sum(row[o+"_rate"] for o in OUTCOMES),100)
        rows.append(row)
    per_seed=pd.DataFrame(rows)
    cols=list(metrics(test))
    summary=per_seed.groupby(["train_wind","checkpoint","eval_wind"])[cols].agg(["mean","std"])
    summary.columns=[a+"_"+("sd" if b=="std" else "mean") for a,b in summary.columns]
    summary=summary.reset_index()
    return per_seed,summary

per_seed,summary=summarize_e4(test)
per_seed.insert(0,"algorithm","dqn")
summary.insert(0,"algorithm","dqn")
per_seed.to_csv(OUT/"e4_per_seed.csv",index=False)
summary.to_csv(OUT/"e4_summary.csv",index=False)
delta_rows=[]
for checkpoint in checkpoints:
    print(f"CHECKPOINT: {checkpoint}")
    for metric in ["mean_return","success_rate","crash_rate","timeout_rate"]:
        a=summary[(summary.train_wind=="none")&(summary.checkpoint==checkpoint)].set_index("eval_wind").loc[winds]
        b=summary[(summary.train_wind=="moderate")&(summary.checkpoint==checkpoint)].set_index("eval_wind").loc[winds]
        p=per_seed[per_seed.checkpoint==checkpoint].pivot(index=["train_seed","eval_wind"],columns="train_wind",values=metric)
        delta=(p["moderate"]-p["none"]).groupby("eval_wind").agg(["mean","std"]).loc[winds]
        table=pd.DataFrame({"standard_mean":a[metric+"_mean"],"standard_sd":a[metric+"_sd"],
                            "robust_mean":b[metric+"_mean"],"robust_sd":b[metric+"_sd"],
                            "paired_change_mean":delta["mean"],"paired_change_sd":delta["std"]})
        print(metric)
        display(table.round(2))
        delta_rows.append(table.reset_index().assign(checkpoint=checkpoint,metric=metric))
pd.concat(delta_rows,ignore_index=True).to_csv(OUT/"e4_paired_changes.csv",index=False)

# %% [markdown]
# ## 8. Training curves and validation diagnostics
# The standard and robust validation curves use their respective training environments; they are not a common-condition evaluation. Compare robustness using the common test conditions in section 9.
# 
# The original no-wind validation logs retain their original classifier; the robust validation logs use the repository classifier. The E4 test tables re-evaluate both groups with the repository classifier. Validation return (unchanged definition) is used for checkpoint selection.

# %%
fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
for ax,(wind,runs) in zip(axes,[("none",standard_runs),("moderate",robust_runs)]):
    for seed in main_seeds:
        e=pd.read_csv(runs[seed]/"episodes.csv")
        ax.plot(e.env_steps,e.episode_return.rolling(100,min_periods=1).mean(),label=f"Seed {seed}")
    ax.set_title(f"Training wind: {wind}")
    ax.set_xlabel("Environment steps")
    ax.grid(alpha=.25); ax.legend()
axes[0].set_ylabel("Training return (100-episode moving mean)")
fig.suptitle("DQN training with and without wind")
show_plot("training_curves")

for metric,ylabel in [("mean_return","Validation mean reward"),("success_rate","Validation success (%)")]:
    plt.figure(figsize=(9,5))
    for wind,runs in [("none",standard_runs),("moderate",robust_runs)]:
        curves=[]
        for seed in main_seeds:
            data=pd.read_csv(runs[seed]/"validation.csv")
            curves.append(pd.Series({int(step):metrics(d)[metric] for step,d in data.groupby("env_steps")},name=seed))
        a=pd.concat(curves,axis=1).dropna()
        mean=a.mean(axis=1); sd=a.std(axis=1,ddof=1)
        x=a.index.to_numpy(dtype=float)
        line,=plt.plot(x,mean.to_numpy(),label=f"Training wind: {wind}")
        plt.fill_between(x,(mean-sd).to_numpy(),(mean+sd).to_numpy(),alpha=.15,color=line.get_color())
    plt.xlabel("Environment steps"); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=.25)
    if metric=="success_rate": plt.ylim(0,100)
    show_plot("validation_"+metric)

# %%
# DQN-specific optimization diagnostics from the saved SB3 logs.
fig,axes=plt.subplots(2,2,figsize=(12,8))
for j,(wind,runs) in enumerate([("none",standard_runs),("moderate",robust_runs)]):
    for seed in main_seeds:
        data=pd.read_csv(runs[seed]/"sb3"/"progress.csv")
        for i,(column,label) in enumerate([("rollout/exploration_rate","Exploration rate (epsilon)"),("train/loss","DQN training loss")]):
            ax=axes[i,j]
            if column in data and "time/total_timesteps" in data:
                d=data[["time/total_timesteps",column]].dropna()
                ax.plot(d["time/total_timesteps"],d[column],alpha=.85,label=f"Seed {seed}")
            ax.set_title(f"{label} | Training wind: {wind}")
            ax.set_xlabel("Environment steps")
            ax.grid(alpha=.25)
            if ax.lines: ax.legend(fontsize=8)
fig.suptitle("DQN optimization diagnostics")
show_plot("dqn_diagnostics")

# %% [markdown]
# ## 9. E4 figures: robustness, failure modes and engine usage
# Error bars are sample SD across the three independently trained agents. Positive success differences and negative crash differences favor moderate-wind training. A higher mean reward does not necessarily imply a higher success rate.

# %%
for checkpoint in checkpoints:
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,(metric,label) in zip(axes,[("mean_return","Mean episodic reward"),("success_rate","Success rate (%)"),("crash_rate","Crash rate (%)")]):
        for train_wind,name in [("none","Standard DQN"),("moderate","Wind-trained DQN")]:
            d=summary[(summary.train_wind==train_wind)&(summary.checkpoint==checkpoint)].set_index("eval_wind").loc[winds]
            ax.errorbar(winds,d[metric+"_mean"],yerr=d[metric+"_sd"],fmt="-o",capsize=4,label=name)
        ax.set_xlabel("Test wind"); ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend(fontsize=8)
        if metric.endswith("_rate"): ax.set_ylim(-5,105)
    fig.suptitle(f"E4: DQN robust training — {checkpoint} checkpoints")
    show_plot(f"robust_training_{checkpoint}")

    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,train_wind in zip(axes,["none","moderate"]):
        d=summary[(summary.train_wind==train_wind)&(summary.checkpoint==checkpoint)].set_index("eval_wind").loc[winds]
        bottom=np.zeros(len(winds))
        for outcome in OUTCOMES:
            y=d[outcome+"_rate_mean"].to_numpy()
            ax.bar(winds,y,bottom=bottom,label=outcome); bottom+=y
        ax.set_title(f"Training wind: {train_wind}"); ax.set_ylim(0,100)
        ax.set_xlabel("Test wind"); ax.set_ylabel("Outcomes (%)"); ax.legend(fontsize=8)
    show_plot(f"outcomes_{checkpoint}")

    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,metric in zip(axes,["success_rate","crash_rate"]):
        p=per_seed[per_seed.checkpoint==checkpoint].pivot(index=["train_seed","eval_wind"],columns="train_wind",values=metric)
        d=(p["moderate"]-p["none"]).groupby("eval_wind").agg(["mean","std"]).loc[winds]
        ax.bar(winds,d["mean"],yerr=d["std"],capsize=4)
        ax.axhline(0,color="black",lw=.8); ax.set_ylabel("Change (percentage points)")
        ax.set_title(metric.replace("_"," ").title()); ax.set_xlabel("Test wind"); ax.grid(axis="y",alpha=.25)
    fig.suptitle(f"Paired effect of wind training — {checkpoint}")
    show_plot(f"paired_effect_{checkpoint}")

    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,metric in zip(axes,["main_engine_steps","side_engine_steps"]):
        for train_wind in ["none","moderate"]:
            d=summary[(summary.train_wind==train_wind)&(summary.checkpoint==checkpoint)].set_index("eval_wind").loc[winds]
            ax.errorbar(winds,d[metric+"_mean"],yerr=d[metric+"_sd"],fmt="-o",capsize=4,label=train_wind)
        ax.set_ylabel(metric.replace("_"," ")); ax.set_xlabel("Test wind"); ax.grid(alpha=.25); ax.legend()
    show_plot(f"engine_usage_{checkpoint}")

# %% [markdown]
# ## 10. Interpretation and export
# The following prints observed results, not assumed improvements. Report the final checkpoint comparison first; include best-checkpoint results separately if enabled. Three seeds provide descriptive variability, not proof of significance. The standard checkpoints were trained on the platform recorded in their metadata; if hardware or package versions differ, disclose that limitation. This E4 uses the fast-tuning 1M budget and its fixed test seeds, not a different team-wide budget. Engine usage is only a proxy for fuel.
# 
# For a direct comparison with PPO E4, use the same checkpoint type, evaluation seeds, outcome classifier and training-budget convention. The saved DQN baseline has exactly 1,000,000 steps; PPO may round its requested steps to complete a rollout.

# %%
for checkpoint in checkpoints:
    print(f"\n{checkpoint.upper()} CHECKPOINTS")
    for wind in winds:
        a=summary[(summary.checkpoint==checkpoint)&(summary.eval_wind==wind)].set_index("train_wind")
        x=a.loc["none","success_rate_mean"]; y=a.loc["moderate","success_rate_mean"]
        print(f"{wind:8s}: success {x:.2f}% -> {y:.2f}% ({y-x:+.2f} pp)")
print("\nResults:",OUT.resolve())
# Optional archive of results (all models, logs, plots and evaluation).
MAKE_ZIP=False
if MAKE_ZIP:
    archive=shutil.make_archive(str(ROOT),"zip",root_dir=ROOT)
    print(archive)

# %% [markdown]
# ## 11. Landing demonstrations: successful landings and crashes
# Replay actual evaluated episodes under no, moderate and strong wind. By default, use the moderate-wind-trained agents and final checkpoints, matching the primary E4 comparison. Choose `DEMO_TRAIN_WIND="none"` for standard agents, or `DEMO_CHECKPOINT="best"` if evaluated. Examples are selected by outcome, not representative statistics. The plot uses the actual horizontal pad range and a normalized y=0 reference, not terrain geometry. Missing outcomes are reported rather than fabricated.

# %%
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

