# -*- coding: utf-8 -*-
# Standalone fast PPO tuning; see notebook for methodology and references.

# # 07 | PPO — fast hyperparameter tuning and full training
# **Autonomous Rocket Landing under Wind Disturbances | Participant B**
# 
# Standalone notebook: install packages, screen **three configurations at 300,000 environment steps each**, select the winner without test-set access, and train the selected configuration from scratch at **1,000,000 steps for each of three independent seeds**. Then evaluate both checkpoint types in four wind conditions, display tables and plots, and save all results. No repository imports or existing models are required. This notebook does not overwrite the earlier PPO experiments.
# 
# **Fast protocol:** one screening training seed (31415), fixed checkpoint-validation episodes, and a separate no-wind selection set. Choose the configuration by the best checkpoint's selection success rate, then mean return, then name. Freeze that choice before fresh full training on seeds 42, 123, 2026. The final test episodes use seeds 60000–60099. Every final run is trained without wind.
# 
# The screen is exploratory: one seed does not estimate between-seed variability, and performance at 300k may not predict 1M performance. The 1M stage evaluates only the selected configuration to save computation; it cannot establish improvement over a freshly retrained original control. Report final mean ± sample SD across the three independent final training seeds. The optional historical reference uses different test seeds and should not be treated as a paired comparison.

# ## 1. Setup
# The original runs used Python 3.12.1, Gymnasium 1.4.0, SB3 2.9.2 and Torch 2.9.1. The installation cell installs missing packages; it does not replace an already working environment. It warns when versions differ. Restart the kernel if installation changes packages that were already imported. Use the same environment for all trials.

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
from stable_baselines3 import PPO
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

# ## 2. Settings, seed separation and outcome definition
# Eight normalized observations and four discrete actions. No changes to the simulator's physics, original reward, time limit (1,000), or wind presets. A success requires a genuine resting terminal state, both legs touching and the lander's center on the pad. The outcome classifier is retained from the preceding tuning notebook, where it was reconstructed from the project description; verify exact equivalence before comparing to historical results. All new configurations and baselines use the same classifier.
# 
# `QUICK=True` is a short integration check, not a report experiment. `RUN_CONFIRM=True` runs the 1M stage automatically. Leave `main_seeds` unchanged for three-seed results. The default requested budget is 3.9M environment steps. PPO completes full 1,024-step rollouts; actual screening and confirmation budgets are 300,032 and 1,000,448 per run, respectively (3,901,440 total). All configurations use one environment and the same rollout size. `screen_seeds` contains only one seed by design; the screen has no between-seed SD.

QUICK=False
RUN_CONFIRM=True                 # Automatically train the winner after screening
RUN_BASELINES=True               # Cheap fixed-policy reference evaluations
RUN_DEMO=False                   # Optional landing GIF, disabled to save time
SCREEN_STEPS=300000
CONFIRM_STEPS=1000000
SCREEN_INTERVAL=50000
CONFIRM_INTERVAL=50000
N_VALIDATION=20
N_SELECTION=20
N_TEST=100
screen_seeds=[31415]             # One common pilot seed to save training time
main_seeds=[42,123,2026]          # Three independent final models
if QUICK:
    SCREEN_STEPS=12000
    CONFIRM_STEPS=12000
    SCREEN_INTERVAL=4000
    CONFIRM_INTERVAL=4000
    N_VALIDATION=3
    N_SELECTION=3
    N_TEST=5
val_seeds=list(range(30000,30000+N_VALIDATION))
selection_seeds=list(range(50000,50000+N_SELECTION))
test_seeds=list(range(60000,60000+N_TEST))
all_seeds=screen_seeds+main_seeds+val_seeds+selection_seeds+test_seeds
assert len(set(all_seeds))==len(all_seeds)
assert len(screen_seeds)>=1 and len(main_seeds)>=2
winds=["none","weak","moderate","strong"]
screen_winds=["none"]
WIND_PRESETS={"none":(0.0,0.0),"weak":(5.0,0.5),"moderate":(10.0,1.0),"strong":(15.0,1.5)}
MAX_STEPS=1000
TRAIN_WIND="none"
SELECTION_RULE="max best-checkpoint no-wind selection success; then mean return; then name"
print("Screening training seed:",screen_seeds,"| final training seeds:",main_seeds)
print("Checkpoint validation:",val_seeds,"| selection:",selection_seeds)
print("Fresh held-out tests:",test_seeds[0],"to",test_seeds[-1])

# ## 3. Three promising configurations, selected before training
# 
# - **A — Original:** same PPO parameters as the original project.
# - **B — Zero entropy:** change only `ent_coef` from 0.01 to 0.0. This tests whether reducing explicit exploration pressure improves deterministic landing performance. It is a hypothesis, not a guarantee.
# - **C — Zoo-1env:** use the LunarLander-v3 RL Zoo preset's `gamma=0.999`, `gae_lambda=0.98`, and `n_epochs=4`. Retain the original network, learning rate, rollout and minibatch sizes, and use one environment instead of the source's 16. This is an adaptation, not an exact reproduction. Fewer epochs reduce the number of optimizer steps per environment interaction. Because multiple parameters change, their individual effects cannot be isolated.
# 
# Sources: [RL Baselines3 Zoo PPO YAML (LunarLander-v3)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml), [Stable-Baselines3 PPO API](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html). Accessed December 10, 2026. No configuration is assumed optimal before the experiment.
# 
# Every candidate collects 1,024 steps per rollout in one environment. Requested budgets and validation intervals are rounded up to common rollout boundaries. The full-training stage keeps the winner's hyperparameters fixed.

original=dict(learning_rate=3e-4, gamma=0.99, n_steps=1024,
              batch_size=64, n_epochs=10, gae_lambda=0.95,
              clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
              max_grad_norm=0.5, net_arch=[64,64])

configs={
    "A_original":deepcopy(original),
    "B_entropy0":dict(original,ent_coef=0.0),
    "C_zoo_1env":dict(original,gamma=0.999,gae_lambda=0.98,n_epochs=4)
}
active_configs=list(configs)
assert "A_original" in active_configs and len(active_configs)>=2
assert len(set(active_configs))==len(active_configs)
for name in active_configs:
    p=configs[name]
    assert p["n_steps"]>1 and p["batch_size"]>1
    assert p["n_steps"]%p["batch_size"]==0
    assert p.get("target_kl") is None, "Cost estimate assumes no early KL stopping"

def get_params(name,steps):
    return deepcopy(configs[name])

# One environment throughout. Align budget AND validation to the common rollout size.
COMMON_ROLLOUT=math.lcm(*(configs[n]["n_steps"] for n in active_configs))
def aligned_steps(steps):
    return ((int(steps)+COMMON_ROLLOUT-1)//COMMON_ROLLOUT)*COMMON_ROLLOUT

def validation_schedule(steps,interval):
    assert steps>0 and interval>0
    end=aligned_steps(steps)
    return sorted(set([aligned_steps(s) for s in range(interval,steps,interval)]+[end]))

SCREEN_ACTUAL=aligned_steps(SCREEN_STEPS)
CONFIRM_ACTUAL=aligned_steps(CONFIRM_STEPS)
config_table=pd.DataFrame({name:get_params(name,SCREEN_STEPS) for name in active_configs}).T
config_table.index.name="configuration"
display(config_table.T)
print("Screening training runs:",len(active_configs)*len(screen_seeds))
print("Screening steps per model (requested/actual):",SCREEN_STEPS,SCREEN_ACTUAL)
print("Screening total actual steps:",len(active_configs)*len(screen_seeds)*SCREEN_ACTUAL)
print("Confirmation steps per model (requested/actual):",CONFIRM_STEPS,CONFIRM_ACTUAL)
print("Winner retraining total actual steps:",len(main_seeds)*CONFIRM_ACTUAL if RUN_CONFIRM else 0)
print("Total actual environment steps:",len(active_configs)*len(screen_seeds)*SCREEN_ACTUAL+(len(main_seeds)*CONFIRM_ACTUAL if RUN_CONFIRM else 0))
print("Common screening validation steps:",validation_schedule(SCREEN_STEPS,SCREEN_INTERVAL))

# Store settings and resume completed runs without overwriting existing work.
protocol=dict(quick=QUICK,screen_steps=SCREEN_STEPS,confirm_steps=CONFIRM_STEPS,
              screen_interval=SCREEN_INTERVAL,confirm_interval=CONFIRM_INTERVAL,
              screen_seeds=screen_seeds,main_seeds=main_seeds,screen_winds=screen_winds,
              validation_seeds=val_seeds,selection_seeds=selection_seeds,test_seeds=test_seeds,
              train_wind=TRAIN_WIND,wind_presets=WIND_PRESETS,max_steps=MAX_STEPS,
              configs={n:configs[n] for n in active_configs},selection_rule=SELECTION_RULE,
              versions=versions,algorithm="ppo",n_envs=1,common_rollout=COMMON_ROLLOUT,
              screen_actual=SCREEN_ACTUAL,confirm_actual=CONFIRM_ACTUAL,code_version="ppo_fast_tuning_v1")
# JSON converts tuples to lists; normalize before comparisons.
protocol=json.loads(json.dumps(protocol,sort_keys=True))
key=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:12]
ROOT=Path("ppo_fast_tuning_results")/(("quick_" if QUICK else "full_")+key)
ROOT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/"figures"
FIG.mkdir(exist_ok=True)


def dump_json(data,path):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    tmp.replace(path)

if (ROOT/"protocol.json").exists():
    assert json.loads((ROOT/"protocol.json").read_text())==protocol
else:
    dump_json(protocol,ROOT/"protocol.json")
config_table.to_csv(ROOT/"configurations.csv")
print("Output directory:",ROOT.resolve())


def show_plot(name):
    plt.tight_layout()
    plt.savefig(FIG/(name+".png"),dpi=180,bbox_inches="tight")
    plt.show()
    plt.close()

# ## 4. Environment and evaluation functions
# Both training and evaluation use the same unmodified environment. Tests use the same strict classifier for every agent. The code checks shape, finite observations, reproducible resets, and terminal/truncated outcome classification before any expensive training.

def make_env(wind="none",render_mode=None,limit=MAX_STEPS):
    power,turbulence=WIND_PRESETS[wind]
    return gym.make("LunarLander-v3",continuous=False,gravity=-10.0,
                    enable_wind=(wind!="none"),wind_power=power,
                    turbulence_power=turbulence,render_mode=render_mode,
                    max_episode_steps=limit)


def classify_outcome(obs,terminated,truncated,env):
    raw=env.unwrapped
    if terminated:
        if raw.game_over:
            return "crash"
        if abs(obs[0])>=1:
            return "out_of_bounds"
        # Center of lander within the actual pad, in Box2D world coordinates.
        on_pad=raw.helipad_x1<=raw.lander.position.x<=raw.helipad_x2
        if not raw.lander.awake and obs[6]>0.5 and obs[7]>0.5 and on_pad:
            return "success"
        return "other"
    if truncated:
        return "timeout"
    return "running"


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
    outcome=classify_outcome(obs,terminated,truncated,env)
    assert outcome!="running", "Expected environment TimeLimit"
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


for wind in winds:
    env=make_env(wind)
    try:
        obs,_=env.reset(seed=42)
        obs2,_=env.reset(seed=42)
        assert obs.shape==(8,) and env.action_space.n==4
        np.testing.assert_allclose(obs,obs2)
        for a in range(4):
            obs,r,terminated,truncated,_=env.step(a)
            assert np.isfinite(obs).all() and np.isfinite(r)
            if terminated or truncated: break
    finally:
        env.close()

env=make_env(limit=1)
try:
    env.reset(seed=42)
    obs,r,terminated,truncated,_=env.step(0)
    assert truncated and not terminated
    assert classify_outcome(obs,terminated,truncated,env)=="timeout"
finally:
    env.close()

# Unit checks for terminal outcomes, independent of physics.
raw=SimpleNamespace(game_over=False,helipad_x1=8,helipad_x2=12,
                    lander=SimpleNamespace(awake=False,position=SimpleNamespace(x=10)))
fake=SimpleNamespace(unwrapped=raw)
s=np.array([0.,0.,0.,0.,0.,0.,1.,1.])
assert classify_outcome(s,True,False,fake)=="success"
raw.lander.position.x=15
assert classify_outcome(s,True,False,fake)=="other"
raw.game_over=True
assert classify_outcome(s,True,False,fake)=="crash"
assert classify_outcome(s,False,True,fake)=="timeout"
print("Environment checks passed")

# ## 5. PPO training callback
# `Monitor` logs completed training episodes. Checkpoint validation runs in a separate environment after the PPO update at a scheduled rollout boundary, including the last update. The highest mean validation return selects the best checkpoint (first checkpoint wins an exact tie). Training samples actions from the policy; validation and test actions are deterministic. No gradient updates occur during evaluation. Save both best and final models and record actual environment steps, validation timing and optimizer minibatch updates.

class TrainingCallback(BaseCallback):
    def __init__(self,folder,schedule,validation_seeds):
        super().__init__()
        self.folder=Path(folder)
        self.schedule=list(schedule)
        self.val_seeds=list(validation_seeds)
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
                self.episodes.append(dict(episode=len(self.episodes)+1,env_steps=self.num_timesteps,
                                          episode_return=ep["r"],episode_length=ep["l"]))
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
        pd.DataFrame(self.episodes,columns=["episode","env_steps","episode_return","episode_length"]).to_csv(self.folder/"episodes.csv",index=False)
        self.last_eval=step
        self.validation_seconds+=time.perf_counter()-start
        print(f"{self.folder.name} | step {step:,} | val return {m['mean_return']:.1f} | success {m['success_rate']:.1f}%",flush=True)

    def _on_rollout_start(self):
        # SB3 performs the previous PPO optimization before this callback.
        if self.num_timesteps in self.schedule and self.last_eval!=self.num_timesteps:
            self.validate()

    def _on_training_end(self):
        if self.last_eval!=self.num_timesteps:
            self.validate()

def train_model(name,seed,steps,interval,stage):
    p=get_params(name,steps)
    actual=aligned_steps(steps)
    schedule=validation_schedule(steps,interval)
    assert actual%p["n_steps"]==0 and all(s%p["n_steps"]==0 for s in schedule)
    folder=ROOT/stage/f"{name}__seed{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    meta_path=folder/"meta.json"
    run_config=dict(configuration=name,train_seed=int(seed),steps=int(steps),
                    actual_target_steps=actual,validation_schedule=schedule,
                    validation_interval=interval,validation_seeds=val_seeds,
                    train_wind=TRAIN_WIND,params=p,versions=versions)
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        if old.get("status")=="complete" and old.get("config")==run_config and all((folder/f).exists() for f in ["best.zip","final.zip","episodes.csv","validation.csv","sb3/progress.csv"]):
            print(folder.name,"already complete; reusing saved run")
            return folder
        raise RuntimeError(f"Incomplete or changed run: {folder}. Rename this one run folder to keep its partial logs, then rerun the training cell.")
    dump_json({"status":"running","config":run_config},meta_path)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    p=p.copy()
    arch=p.pop("net_arch")
    env=Monitor(make_env(TRAIN_WIND))
    logger=None
    try:
        model=PPO("MlpPolicy",env,seed=seed,device="cpu",verbose=0,
                  policy_kwargs=dict(net_arch=arch),**p)
        logger=configure(str(folder/"sb3"),["csv"])
        model.set_logger(logger)
        callback=TrainingCallback(folder,schedule,val_seeds)
        start=time.perf_counter()
        model.learn(total_timesteps=actual,callback=callback,log_interval=1)
        elapsed=time.perf_counter()-start
        model.logger.record("time/total_timesteps",model.num_timesteps)
        model.logger.dump(step=model.num_timesteps)
        assert model.num_timesteps==actual
        assert [int(d.env_steps.iloc[0]) for d in callback.validation]==schedule
        model.save(str(folder/"final.zip"))
        pd.DataFrame(callback.episodes,columns=["episode","env_steps","episode_return","episode_length"]).to_csv(folder/"episodes.csv",index=False)
        meta=dict(status="complete",config=run_config,actual_env_steps=int(model.num_timesteps),
                  optimizer_steps=int((model.num_timesteps//p["n_steps"])*p["n_epochs"]*(p["n_steps"]//p["batch_size"])),
                  ppo_epochs=int(getattr(model,"_n_updates",-1)),
                  episodes=len(callback.episodes),best_val_step=callback.best_step,
                  best_val_return=float(callback.best_return),
                  train_seconds=elapsed-callback.validation_seconds,
                  validation_seconds=callback.validation_seconds)
        dump_json(meta,meta_path)
    finally:
        if logger is not None: logger.close()
        env.close()
    return folder


def evaluate_saved(folder,name,seed,checkpoint,episode_seeds,stage,conditions):
    # Cache each completed evaluation; different protocols use different directories.
    cache=folder/f"{stage}_{checkpoint}_eval.csv"
    if cache.exists():
        data=pd.read_csv(cache)
        assert len(data)==len(conditions)*len(episode_seeds)
        assert set(data.eval_wind)==set(conditions)
        assert set(data.eval_seed)==set(episode_seeds)
        assert set(data.configuration)=={name} and set(data.train_seed)=={seed}
        assert set(data.checkpoint)=={checkpoint} and set(data.stage)=={stage}
        assert not data.duplicated(["eval_wind","eval_seed"]).any()
        print(f"Reusing evaluation: {name} seed={seed} {checkpoint} {stage}")
        return data
    model=PPO.load(str(folder/(checkpoint+".zip")),device="cpu")
    rows=[]
    for wind in conditions:
        data=evaluate_model(model,wind,episode_seeds)
        data["configuration"]=name
        data["train_seed"]=seed
        data["checkpoint"]=checkpoint
        data["eval_wind"]=wind
        data["stage"]=stage
        rows.append(data)
        m=metrics(data)
        print(f"{stage}: {name} seed={seed} {checkpoint} {wind}: return {m['mean_return']:.2f}, success {m['success_rate']:.1f}%",flush=True)
    data=pd.concat(rows,ignore_index=True)
    tmp=cache.with_suffix(".tmp")
    data.to_csv(tmp,index=False)
    tmp.replace(cache)
    return data

# ## 6. Optional small integration test
# Disabled by default to avoid extra training. If desired, use `QUICK=True` in section 2 to test the entire pipeline with reduced budgets.

RUN_SMOKE=False
if RUN_SMOKE:
    f=train_model("A_original",42,12000,4000,"smoke")
    m=PPO.load(str(f/"best.zip"),device="cpu")
    display(evaluate_model(m,"none",[40000,40001]))

# ## 7. Stage 1 — 300k-step screening
# Train only three models, one per configuration. Validation chooses the best checkpoint by mean return; a separate selection set assesses best and final checkpoints without wind. We use the same training seed for a controlled, economical screen. Wind robustness is evaluated only after the winner is frozen and retrained.

screen_runs={}
selection_rows=[]
screen_meta=[]
for name in active_configs:
    for seed in screen_seeds:
        folder=train_model(name,seed,SCREEN_STEPS,SCREEN_INTERVAL,"screen")
        screen_runs[name,seed]=folder
        meta=json.loads((folder/"meta.json").read_text())
        screen_meta.append(dict(configuration=name,train_seed=seed,
                                **{k:meta[k] for k in ["actual_env_steps","optimizer_steps","episodes","best_val_step","best_val_return","train_seconds"]}))
        # Compare best and final on the independent selection set (not test seeds).
        for checkpoint in ["best","final"]:
            selection_rows.append(evaluate_saved(folder,name,seed,checkpoint,selection_seeds,"selection",screen_winds))
        pd.concat(selection_rows,ignore_index=True).to_csv(ROOT/"selection_episodes.csv",index=False)
        pd.DataFrame(screen_meta).to_csv(ROOT/"screen_training.csv",index=False)
selection=pd.concat(selection_rows,ignore_index=True)
screen_training=pd.DataFrame(screen_meta)
display(screen_training.round(2))

# ## 8. Selection results
# Compute metrics per trained model and aggregate by configuration. In the one-seed screening stage, the SD column is missing (`NaN`), not zero. Between-seed SD is calculated for the three final models only.

def summarize(data,expected_configs,expected_seeds,expected_eval_seeds,conditions):
    keys=["configuration","train_seed","checkpoint","eval_wind"]
    expected=len(expected_configs)*len(expected_seeds)*2*len(conditions)*len(expected_eval_seeds)
    assert len(data)==expected, (len(data),expected)
    assert not data.duplicated(keys+["eval_seed"]).any()
    assert set(data.configuration)==set(expected_configs)
    assert set(data.train_seed)==set(expected_seeds)
    assert set(data.checkpoint)=={"best","final"}
    assert set(data.eval_wind)==set(conditions)
    rows=[]
    for key,d in data.groupby(keys):
        assert len(d)==len(expected_eval_seeds) and set(d.eval_seed)==set(expected_eval_seeds)
        row=dict(zip(keys,key))
        row.update(metrics(d))
        assert np.isclose(sum(row[k] for k in ["success_rate","crash_rate","timeout_rate","out_of_bounds_rate","other_rate"]),100)
        rows.append(row)
    per_seed=pd.DataFrame(rows)
    cols=list(metrics(data))
    summary=per_seed.groupby(["configuration","checkpoint","eval_wind"])[cols].agg(["mean","std"])
    summary.columns=[a+"_"+b for a,b in summary.columns]
    return per_seed,summary.reset_index()

selection_per_seed,selection_summary=summarize(selection,active_configs,screen_seeds,selection_seeds,screen_winds)
selection_per_seed.to_csv(ROOT/"selection_per_seed.csv",index=False)
selection_summary.to_csv(ROOT/"selection_summary.csv",index=False)
columns=["configuration","mean_return_mean","mean_return_std","success_rate_mean","success_rate_std","crash_rate_mean","timeout_rate_mean"]
print("Selection-set comparison, best checkpoints, no wind")
display(selection_summary[(selection_summary.checkpoint=="best") & (selection_summary.eval_wind=="none")][[c for c in columns if not c.endswith("_std")]].round(2))

# ### 8.1 Freeze the winner
# Choose the largest no-wind landing success on the separate selection set, breaking ties by mean reward and then configuration name. Never use the fresh test set to select settings. The selected configuration is saved in JSON before the 1M runs.

rank=selection_summary[(selection_summary.checkpoint=="best") & (selection_summary.eval_wind=="none")].copy()
rank=rank.sort_values(["success_rate_mean","mean_return_mean","configuration"],
                      ascending=[False,False,True]).reset_index(drop=True)
rank.insert(0,"rank",np.arange(1,len(rank)+1))
rank=rank.merge(screen_training.groupby("configuration")[["train_seconds","optimizer_steps"]].mean().reset_index(),on="configuration")
rank.to_csv(ROOT/"ranking.csv",index=False)
display(rank[["rank",*[c for c in columns if not c.endswith("_std")],"train_seconds","optimizer_steps"]].round(2))
winner=str(rank.iloc[0].configuration)
frozen={"winner":winner,"rule":SELECTION_RULE,"protocol_key":key,
        "screen_params":get_params(winner,SCREEN_STEPS),
        "confirmation_params":get_params(winner,CONFIRM_STEPS),
        "screen_steps":SCREEN_STEPS,"confirmation_steps":CONFIRM_STEPS}
if (ROOT/"selected_configuration.json").exists():
    previous=json.loads((ROOT/"selected_configuration.json").read_text())
    assert previous==frozen, "Selection changed. Use a new protocol before confirmatory testing."
else:
    dump_json(frozen,ROOT/"selected_configuration.json")
print("Selected for confirmation:",winner)
display(pd.Series(frozen["confirmation_params"],name="Frozen hyperparameters"))

# ## 9. Screening plots
# Compare training curves, checkpoint validation, best/final selection results and computational cost. Single-seed screening plots deliberately omit seed-variability error bars.

plt.figure(figsize=(9,5))
for name in active_configs:
    for seed in screen_seeds:
        e=pd.read_csv(screen_runs[name,seed]/"episodes.csv")
        plt.plot(e.env_steps,e.episode_return.rolling(50,min_periods=1).mean(),label=f"{name}, seed {seed}",alpha=.85)
plt.xlabel("Environment steps"); plt.ylabel("Return (50-episode moving mean)")
plt.title("300k screening: training curves"); plt.grid(alpha=.25); plt.legend()
show_plot("screen_learning_curves")

for metric,ylabel in [("mean_return","Validation mean reward"),("success_rate","Validation success (%)")]:
    plt.figure(figsize=(9,5))
    for name in active_configs:
        for seed in screen_seeds:
            v=pd.read_csv(screen_runs[name,seed]/"validation.csv")
            rows=[(step,metrics(d)[metric]) for step,d in v.groupby("env_steps")]
            x,y=zip(*rows)
            plt.plot(x,y,"-o",label=f"{name}, seed {seed}")
    if metric=="mean_return": plt.axhline(200,ls="--",color="gray",label="Reward 200 reference")
    else: plt.ylim(0,100)
    plt.xlabel("Environment steps"); plt.ylabel(ylabel)
    plt.title("Screening: checkpoint validation"); plt.grid(alpha=.25); plt.legend()
    show_plot("screen_validation_"+metric)

order=rank.configuration.tolist()
x=np.arange(len(order)); width=.35
for metric,ylabel in [("mean_return","Selection mean reward"),("success_rate","Selection success (%)")]:
    plt.figure(figsize=(8,5))
    for checkpoint,offset in [("final",-width/2),("best",width/2)]:
        d=selection_summary[(selection_summary.checkpoint==checkpoint) & (selection_summary.eval_wind=="none")].set_index("configuration").loc[order]
        plt.bar(x+offset,d[metric+"_mean"],width,label=checkpoint)
    plt.xticks(x,order); plt.ylabel(ylabel); plt.legend(); plt.grid(axis="y",alpha=.25)
    if metric=="success_rate": plt.ylim(0,100)
    plt.title("Screening: independent selection episodes, no wind")
    show_plot("screen_final_vs_best_"+metric)
print("Winner:",winner)
display(rank[["rank","configuration","success_rate_mean","mean_return_mean","train_seconds","optimizer_steps"]].round(2))

# ### PPO diagnostics and computational cost
# The six diagnostic plots use a fixed screening seed: policy entropy (negative of entropy loss), approximate KL, clip fraction, value loss, policy gradient loss and explained variance. These quantities diagnose optimization; no single diagnostic proves a policy is better. Optimizer steps count minibatch updates (assuming no early KL stopping), not environment steps.

for col,label in [("train/entropy_loss","Policy entropy"),
                  ("train/approx_kl","Approximate KL divergence"),
                  ("train/clip_fraction","Clip fraction"),
                  ("train/value_loss","Value loss"),
                  ("train/policy_gradient_loss","Policy gradient loss"),
                  ("train/explained_variance","Explained variance")]:
    plt.figure(figsize=(10,5))
    for name in order:
        # Show a fixed first screening seed for diagnostics, not the best seed.
        d=pd.read_csv(screen_runs[name,screen_seeds[0]]/"sb3/progress.csv")
        if col not in d or "time/total_timesteps" not in d: continue
        d=d.dropna(subset=[col,"time/total_timesteps"])
        y=(-d[col] if col=="train/entropy_loss" else d[col]).rolling(20,min_periods=1).mean()
        plt.plot(d["time/total_timesteps"],y,label=name)
    plt.xlabel("Environment steps"); plt.ylabel(label)
    plt.title(f"Diagnostics: fixed screening seed {screen_seeds[0]}")
    if plt.gca().lines: plt.legend(fontsize=8)
    plt.grid(alpha=.25); show_plot("diagnostic_"+col.replace("/","_"))

cost=screen_training.groupby("configuration")[["train_seconds","optimizer_steps"]].mean()
print("Cost per independently trained model")
display(cost.round(2)); cost.to_csv(ROOT/"screen_cost.csv")
plt.figure(figsize=(8,4))
plt.bar(cost.index,cost.train_seconds/60)
plt.ylabel("Training time (minutes, excluding validation)")
plt.title("Measured screening compute cost")
plt.grid(axis="y",alpha=.25); show_plot("screen_cost")

# ## 10. Stage 2 — retrain only the selected configuration at 1M steps
# This stage runs automatically by default. The winner is trained from scratch on seeds 42, 123, 2026, using the frozen hyperparameters (1,000,448 actual steps per seed). Evaluate final and validation-selected checkpoints on fresh held-out test episodes under all four winds. No tuning or reselection is allowed after viewing these tests. Completed runs and evaluations are cached. No second 1M original control is trained unless it wins the screen.

confirmation_names=[winner]
if RUN_CONFIRM:
    final_rows=[]
    confirm_meta=[]
    confirm_runs={}
    for name in confirmation_names:
        for seed in main_seeds:
            folder=train_model(name,seed,CONFIRM_STEPS,CONFIRM_INTERVAL,"confirm")
            confirm_runs[name,seed]=folder
            m=json.loads((folder/"meta.json").read_text())
            confirm_meta.append(dict(configuration=name,train_seed=seed,
                                     **{k:m[k] for k in ["actual_env_steps","optimizer_steps","episodes","best_val_step","best_val_return","train_seconds"]}))
            for checkpoint in ["best","final"]:
                final_rows.append(evaluate_saved(folder,name,seed,checkpoint,test_seeds,"test",winds))
            pd.concat(final_rows,ignore_index=True).to_csv(ROOT/"test_episodes.csv",index=False)
            pd.DataFrame(confirm_meta).to_csv(ROOT/"confirm_training.csv",index=False)
    test=pd.concat(final_rows,ignore_index=True)
    test_per_seed,test_summary=summarize(test,confirmation_names,main_seeds,test_seeds,winds)
    test_per_seed.to_csv(ROOT/"test_per_seed.csv",index=False)
    test_summary.to_csv(ROOT/"test_summary.csv",index=False)
    display(test_summary[["configuration","checkpoint","eval_wind","mean_return_mean","mean_return_std","success_rate_mean","success_rate_std","crash_rate_mean","timeout_rate_mean"]].round(2))
else:
    print("Confirmation disabled. Set RUN_CONFIRM=True in this cell to start the final experiment.")

# ## 11. Full-training results, baselines and robustness plots
# The following plots and tables use only fresh full-training test results, not the 300k selection data. Each PPO mean and error bar is based on three independent training seeds. Random and heuristic baselines are fixed policies; their test means are shown without training-seed SD. Both best and final checkpoints are retained.

if RUN_CONFIRM:
    # Full-training learning curves for every independent seed.
    plt.figure(figsize=(9,5))
    for seed in main_seeds:
        e=pd.read_csv(confirm_runs[winner,seed]/"episodes.csv")
        plt.plot(e.env_steps,e.episode_return.rolling(100,min_periods=1).mean(),label=f"Seed {seed}")
    plt.xlabel("Environment steps"); plt.ylabel("Return (100-episode moving mean)")
    plt.title(f"{winner}: 1M training curves"); plt.grid(alpha=.25); plt.legend()
    show_plot("winner_training_curves")

    for metric,ylabel in [("mean_return","Validation mean reward"),("success_rate","Validation success (%)")]:
        plt.figure(figsize=(9,5))
        rows=[]
        for seed in main_seeds:
            v=pd.read_csv(confirm_runs[winner,seed]/"validation.csv")
            for step,d in v.groupby("env_steps"):
                rows.append(dict(env_steps=step,seed=seed,value=metrics(d)[metric]))
        v=pd.DataFrame(rows)
        for seed,d in v.groupby("seed"):
            plt.plot(d.env_steps,d.value,alpha=.45,label=f"Seed {seed}")
        a=v.groupby("env_steps").value.agg(["mean","std","count"])
        a=a[a["count"]==len(main_seeds)]
        x=a.index.to_numpy(dtype=float); y=a["mean"].to_numpy(); sd=a["std"].to_numpy()
        plt.plot(x,y,"k-o",markersize=3,label="Mean")
        plt.fill_between(x,y-sd,y+sd,alpha=.15,color="black",label="± SD")
        if metric=="mean_return": plt.axhline(200,ls="--",color="gray")
        else: plt.ylim(0,100)
        plt.xlabel("Environment steps"); plt.ylabel(ylabel); plt.title(f"{winner}: full validation")
        plt.grid(alpha=.25); plt.legend(); show_plot("winner_validation_"+metric)

    for checkpoint in ["best","final"]:
        for metric in ["success_rate","mean_return"]:
            p=test_per_seed[test_per_seed.checkpoint==checkpoint].pivot(index="train_seed",columns="eval_wind",values=metric).loc[main_seeds,winds]
            p.loc["Mean"]=p.mean(axis=0)
            p.loc["SD"]=p.loc[main_seeds].std(ddof=1)
            print(checkpoint,metric); display(p.round(2)); p.to_csv(ROOT/f"test_{checkpoint}_{metric}_by_seed.csv")
    baseline_summary=pd.DataFrame()
    if RUN_BASELINES:
        def random_policy(env,obs,rng): return int(rng.integers(0,4))
        def heuristic_policy(env,obs,rng): return int(heuristic(env.unwrapped,obs))
        base_rows=[]
        for wind in winds:
            for name,policy in [("Random",random_policy),("Heuristic",heuristic_policy)]:
                data=evaluate(policy,wind,test_seeds)
                data["algorithm"]=name; data["eval_wind"]=wind
                base_rows.append(data)
        baselines=pd.concat(base_rows,ignore_index=True)
        baselines.to_csv(ROOT/"test_baselines.csv",index=False)
        baseline_summary=pd.DataFrame([dict(algorithm=name,eval_wind=wind,**metrics(data)) for (name,wind),data in baselines.groupby(["algorithm","eval_wind"])])
        baseline_summary.to_csv(ROOT/"test_baseline_summary.csv",index=False)
        display(baseline_summary.round(2))

    def test_table(checkpoint):
        return test_summary[test_summary.checkpoint==checkpoint].set_index("eval_wind").loc[winds]

    for metric,ylabel in [("mean_return","Mean episodic reward"),("success_rate","Landing success (%)"),("crash_rate","Crash rate (%)"),("timeout_rate","Timeout rate (%)"),("mean_length","Mean episode length"),("main_engine_steps","Main engine steps"),("side_engine_steps","Side engine steps")]:
        plt.figure(figsize=(8,5))
        for checkpoint in ["best","final"]:
            d=test_table(checkpoint)
            plt.errorbar(winds,d[metric+"_mean"],yerr=d[metric+"_std"],fmt="-o",capsize=4,label=checkpoint)
        if not baseline_summary.empty:
            for name in ["Random","Heuristic"]:
                d=baseline_summary[baseline_summary.algorithm==name].set_index("eval_wind").loc[winds]
                plt.plot(winds,d[metric],"--s",label=name)
        if metric=="mean_return": plt.axhline(200,ls=":",color="gray")
        if metric.endswith("rate"): plt.ylim(-5,105)
        plt.xlabel("Wind condition"); plt.ylabel(ylabel); plt.title(f"{winner}: fresh test — {ylabel}")
        plt.legend(); plt.grid(alpha=.25); show_plot("test_"+metric)

    d=test_table("best")
    plt.figure(figsize=(8,5)); bottom=np.zeros(len(winds))
    for outcome in ["success","crash","out_of_bounds","timeout","other"]:
        y=d[outcome+"_rate_mean"].to_numpy()
        plt.bar(winds,y,bottom=bottom,label=outcome); bottom+=y
    assert np.allclose(bottom,100)
    plt.ylabel("Episode outcomes (%)"); plt.ylim(0,100); plt.title("Best checkpoints: outcomes")
    plt.legend(); show_plot("test_outcomes")

    d=test[test.checkpoint=="best"]
    plt.figure(figsize=(8,5))
    plt.boxplot([d[d.eval_wind==w].episode_return for w in winds])
    plt.xticks(range(1,len(winds)+1),winds)
    plt.ylabel("Episode reward"); plt.title("Best checkpoints: pooled test episodes (descriptive)")
    plt.grid(axis="y",alpha=.25); show_plot("test_reward_distribution")

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    x=np.arange(len(main_seeds)); width=.35
    for ax,metric,label in zip(axes,["mean_return","success_rate"],["Mean reward","Success (%)"]):
        for checkpoint,offset in [("final",-width/2),("best",width/2)]:
            a=test_per_seed[(test_per_seed.checkpoint==checkpoint)&(test_per_seed.eval_wind=="none")].set_index("train_seed").loc[main_seeds]
            ax.bar(x+offset,a[metric],width,label=checkpoint)
        ax.set_xticks(x,main_seeds); ax.set_xlabel("Training seed"); ax.set_ylabel(label); ax.legend(); ax.grid(axis="y",alpha=.25)
    show_plot("test_checkpoint_comparison")

    # Reference only: the old notebook used a DIFFERENT test set and its classifier
    # must be checked for exact agreement. This is not a controlled treatment effect.
    historical=pd.DataFrame({"eval_wind":winds,"historical_reward":[224.73,208.67,164.60,100.23],"historical_success":[62.00,52.00,31.00,17.00]}).set_index("eval_wind")
    print("Historical original PPO reference (rounded earlier terminal rewards; old test seeds 10000–10099; descriptive only)")
    d=test_table("best")
    display(historical.join(d[["mean_return_mean","success_rate_mean"]]).round(2))
    for checkpoint in ["best","final"]:
        d=test_table(checkpoint)
        print(f"{winner} | {checkpoint}: no-wind reward {d.loc['none','mean_return_mean']:.2f} ± {d.loc['none','mean_return_std']:.2f}; success {d.loc['none','success_rate_mean']:.2f} ± {d.loc['none','success_rate_std']:.2f} pp; strong-wind success {d.loc['strong','success_rate_mean']:.2f}%")
else:
    print("Confirmation disabled: only screening results are available.")

if RUN_CONFIRM:
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    diag=[("train/entropy_loss","Policy entropy"),("train/approx_kl","Approximate KL"),
          ("train/clip_fraction","Clip fraction"),("train/value_loss","Value loss"),
          ("train/policy_gradient_loss","Policy gradient loss"),("train/explained_variance","Explained variance")]
    for ax,(col,label) in zip(axes.flat,diag):
        for seed in main_seeds:
            data=pd.read_csv(confirm_runs[winner,seed]/"sb3/progress.csv")
            if col not in data or "time/total_timesteps" not in data:
                continue
            data=data.dropna(subset=[col,"time/total_timesteps"])
            y=(-data[col] if col=="train/entropy_loss" else data[col]).rolling(20,min_periods=1).mean()
            ax.plot(data["time/total_timesteps"],y,label=f"Seed {seed}")
        ax.set_title(label); ax.set_xlabel("Environment steps"); ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=8)
    fig.suptitle("Selected PPO: full-training diagnostics (20-log moving average)")
    show_plot("winner_ppo_diagnostics")


# ## 12. Optional landing demonstration
# Render an actual episode using the winner's saved confirmation checkpoint (fixed model seed and fixed test episode seed). Record a GIF and trajectory without selecting only a successful episode. When confirmation is disabled, this cell does not simulate anything. This is a visualization, not an extra independent training seed.

if RUN_CONFIRM and RUN_DEMO:
    model=PPO.load(str(confirm_runs[winner,main_seeds[0]]/"best.zip"),device="cpu")
    env=make_env("moderate",render_mode="rgb_array")
    frames=[]; trajectory=[]; total=0.0
    try:
        obs,_=env.reset(seed=test_seeds[0])
        trajectory.append(obs.copy())
        for t in range(MAX_STEPS):
            if t%4==0: frames.append(PILImage.fromarray(env.render()).resize((450,300)))
            action,_=model.predict(obs,deterministic=True)
            obs,r,terminated,truncated,_=env.step(int(np.asarray(action).item()))
            total+=r; trajectory.append(obs.copy())
            if terminated or truncated: break
        frames.append(PILImage.fromarray(env.render()).resize((450,300)))
        outcome=classify_outcome(obs,terminated,truncated,env)
    finally:
        env.close()
    gif=ROOT/"tuned_landing.gif"
    frames[0].save(gif,save_all=True,append_images=frames[1:],duration=80,loop=0)
    tr=np.array(trajectory)
    pd.DataFrame(tr,columns=["x","y","vx","vy","angle","omega","left","right"]).to_csv(ROOT/"trajectory.csv",index=False)
    print("Outcome:",outcome,"| return:",round(total,2))
    display(Image(filename=str(gif)))
    plt.figure(figsize=(6,5)); plt.plot(tr[:,0],tr[:,1],label="Trajectory")
    plt.plot([-.2,.2],[0,0],"k-",linewidth=3,label="Pad reference")
    plt.scatter(tr[-1,0],tr[-1,1],label=outcome)
    plt.xlabel("Normalized x"); plt.ylabel("Normalized y"); plt.legend(); show_plot("tuned_trajectory")

# ## 13. Interpretation and limitations
# - Report the actual screen ranking as exploratory; it uses one seed and a shorter horizon. Do not claim a configuration is universally optimal or that it outperforms the original at a matched 1M budget. The 1M stage retrains only the selected configuration and reports fresh held-out test results (three-seed mean ± sample SD).
# - Configuration C adapts the public Zoo preset to one environment, not the original 16; configuration B varies only the entropy coefficient. The actual step budget is slightly above DQN's because PPO completes whole rollouts. No results were fabricated. Training is without wind; E4 robust training is separate.
# - The old outcome classifier may differ from this reconstructed version; verify before comparing historical percentages. Historical results are context only, on different test seeds. Keep one common budget and checkpoint rule for all algorithms in the main report.
# - If testing more hyperparameters after viewing the final test, reserve another untouched test set. Report optimization cost and observed variability. Quick mode is an integration check only.
# 
# **AI-use:** AI helped adapt the prior tuning notebook and automate analysis; verify the implementation and disclose actual contributions.
# 
# ## 14. Save outputs
# All new models, metadata, CSVs and PNGs are under `ppo_fast_tuning_results/`. Completed training runs and checkpoint evaluations are reusable if the settings are unchanged. Use `MAKE_ZIP=True` to archive results.

print("Saved results:",ROOT.resolve())
MAKE_ZIP=False
if MAKE_ZIP:
    archive=shutil.make_archive(str(ROOT),"zip",root_dir=ROOT)
    print("Archive:",Path(archive).resolve())
