"""1 構成を学習し、演算ごと・桁ごとの正解率を出す (どこで間違えているかの診断用)。"""
import json, sys, os, torch
from train import run
from tinyllm import TinyLM, make_dataset, evaluate, OPS, STOI
cfg=json.loads(sys.argv[1]); seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
steps=int(sys.argv[3]) if len(sys.argv)>3 else 25000
os.makedirs("ckpt",exist_ok=True); path="ckpt/diag_{seed}.pt"
run((cfg,seed,steps,0.02,path))
ck=torch.load(path.format(seed=seed)); m=TinyLM(**cfg); m.load_state_dict(ck["state"])
d=make_dataset(); acc,ok=evaluate(m,d)
with torch.no_grad():
    lg=m(d[:,:4]); tp=m.out_ids[lg[:,2].argmax(-1)]; up=m.out_ids[lg[:,3].argmax(-1)]
print("acc",acc)
for op in OPS:
    k=d[:,1]==STOI[op]
    print(op, f"all={ok[k].float().mean():.2f} T={(tp==d[:,3])[k].float().mean():.2f} U(teacher-forced)={(up==d[:,4])[k].float().mean():.2f}")
