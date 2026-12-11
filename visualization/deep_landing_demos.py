"""Replay genuine success/crash examples from saved common-evaluator episodes.
No training. Call from a notebook after running the optional evaluation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from tools.deep_artifacts import ROOT, deep_runs, read_evaluation


def landing_demos(algo, train_wind="moderate", checkpoint="final", root=ROOT):
    from IPython.display import display, Image
    from PIL import Image as PILImage
    import matplotlib.pyplot as plt
    from evaluate import load_agent
    from environment.lunar_lander import make_env
    from environment.outcome import classify_outcome
    root = Path(root)
    data=read_evaluation(algo,"shared",root)
    if data.empty:
        print("No shared-seed evaluations yet. Enable evaluation first (no retraining).")
        return pd.DataFrame()
    runmap={m["run_id"]:m for m in deep_runs(algo,root)}
    data=data[data.train_wind.eq(train_wind)]
    data=data[data.run_id.str.endswith("__best").eq(checkpoint=="best")]
    winds=("none","moderate","strong"); outcomes=("success","crash")
    fig_dir=root/"results/figures/deep"/algo/"replays"/f"{train_wind}_{checkpoint}"
    csv_dir=root/"results/eval/deep"/algo/"replays"/f"{train_wind}_{checkpoint}"
    fig_dir.mkdir(parents=True,exist_ok=True); csv_dir.mkdir(parents=True,exist_ok=True)
    colors={"success":"forestgreen","crash":"crimson"}; examples={}; rows=[]
    for wind in winds:
        for outcome in outcomes:
            subset=data[(data.eval_wind==wind)&(data.outcome==outcome)].sort_values(["train_seed","eval_seed"])
            for r in subset.itertuples():
                rid=r.run_id.removesuffix("__best")
                if rid not in runmap: continue
                m=runmap[rid]
                path=root/m["model_path" if checkpoint=="final" else "best_model_path"]
                if not path.is_file(): continue
                agent,_=load_agent(algo,path)
                env=make_env(wind=wind,render_mode="rgb_array")
                frames=[]; traj=[]; total=0.; steps=0
                try:
                    obs,_=env.reset(seed=int(r.eval_seed)); traj.append(obs.copy())
                    terminated=truncated=False
                    while not (terminated or truncated):
                        if steps%4==0: frames.append(PILImage.fromarray(env.render()).copy())
                        obs,reward,terminated,truncated,_=env.step(agent.act(obs,deterministic=True))
                        total+=float(reward); steps+=1; traj.append(obs.copy())
                    frames.append(PILImage.fromarray(env.render()).copy())
                    actual=classify_outcome(obs,terminated,truncated,env)
                finally: env.close()
                if actual!=outcome: continue
                tr=np.asarray(traj); name=f"{wind}_{outcome}"
                gif=fig_dir/f"{name}.gif"
                frames[0].save(gif,save_all=True,append_images=frames[1:],duration=80,loop=0)
                pd.DataFrame(tr,columns=["x","y","vx","vy","angle","omega","left","right"]).to_csv(csv_dir/f"{name}_trajectory.csv",index=False)
                row=dict(algorithm=algo,train_wind=train_wind,checkpoint=checkpoint,eval_wind=wind,outcome=actual,train_seed=r.train_seed,eval_seed=r.eval_seed,episode_return=total,episode_length=steps)
                rows.append(row); examples[(wind,outcome)]=(tr,row)
                print(f"{wind}: {outcome} | reward {total:.2f} | train/test seeds {r.train_seed}/{r.eval_seed}")
                display(Image(filename=str(gif)))
                break
            if (wind,outcome) not in examples: print(f"No verified {outcome} for {wind}.")
    fig,axes=plt.subplots(2,3,figsize=(15,9),sharex=True,sharey=True)
    for i,outcome in enumerate(outcomes):
        for j,wind in enumerate(winds):
            ax=axes[i,j]; ax.axvspan(-.2,.2,color="green",alpha=.07); ax.plot([-.2,.2],[0,0],"k-",lw=3)
            if (wind,outcome) in examples:
                tr,r=examples[(wind,outcome)]; ax.plot(tr[:,0],tr[:,1],color=colors[outcome],lw=2)
                ax.scatter(*tr[0,:2],color="royalblue",s=45); ax.scatter(*tr[-1,:2],color=colors[outcome],marker="*" if outcome=="success" else "X",s=110)
                ax.set_title(f"{wind} | {outcome}\nR={r['episode_return']:.1f}; seeds {r['train_seed']}/{r['eval_seed']}")
            else: ax.set_title(f"{wind} | {outcome}"); ax.text(.5,.5,"No example",transform=ax.transAxes,ha="center")
            ax.set(xlabel="Normalized x",ylabel="Normalized y"); ax.grid(alpha=.25)
    fig.suptitle(f"{algo.upper()} — {train_wind}-trained {checkpoint} checkpoints"); fig.tight_layout(); fig.savefig(fig_dir/"success_vs_crash.png",dpi=220); plt.show(); plt.close(fig)
    table=pd.DataFrame(rows,columns=["algorithm","train_wind","checkpoint","eval_wind","outcome","train_seed","eval_seed","episode_return","episode_length"])
    table.to_csv(csv_dir/"landing_demonstrations.csv",index=False); return table
