import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("results/eval/dqn_best.csv")

seeds=[42,123,2026]
winds=["none","weak","moderate","strong"]

R=np.zeros((3,4))
S=np.zeros((3,4))

for i in range(len(seeds)):
    for j in range(len(winds)):
        data=df[(df["train_seed"]==seeds[i]) &
                (df["eval_wind"]==winds[j])]

        R[i,j]=data["episode_return"].mean()
        S[i,j]=100*np.mean(data["outcome"]=="success")

reward=pd.DataFrame(R,index=seeds,columns=winds)
success=pd.DataFrame(S,index=seeds,columns=winds)

print("Mean reward:")
print(reward)

print("\nSuccess rate (%):")
print(success)

print("\nMean reward and SD:")
print(np.mean(R,axis=0))
print(np.std(R,axis=0,ddof=1))

print("\nMean success rate and SD:")
print(np.mean(S,axis=0))
print(np.std(S,axis=0,ddof=1))

reward.to_csv("results/eval/dqn_best_reward.csv")
success.to_csv("results/eval/dqn_best_success.csv")