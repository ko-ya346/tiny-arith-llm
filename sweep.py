"""複数構成 × 複数 seed を並列で回す。"""
import json, sys
from multiprocessing import Pool
from train import run
from tinyllm import TinyLM, n_params

if __name__ == "__main__":
    cfgs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    seeds, steps, lr = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    teacher = sys.argv[5] if len(sys.argv) > 5 else None
    tau = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
    jobs = [(c, s, steps, lr, "", teacher, tau, 0.5) for c in cfgs for s in range(seeds)]
    with Pool(12) as p:
        res = p.map(run, jobs)
    for i, c in enumerate(cfgs):
        accs = sorted([r[1] for r in res[i*seeds:(i+1)*seeds]], reverse=True)
        print(n_params(TinyLM(**c)), json.dumps(c), " ".join(f"{a:.3f}" for a in accs[:4]))
