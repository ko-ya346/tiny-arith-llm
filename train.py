"""学習スクリプト。全 390 問を full-batch で学習し、全問題の完全一致率で評価する。

usage: uv run python train.py '{"d":4,"mlp":"bilinear","hidden":2}' --seeds 8 --steps 20000
"""
import argparse
import json
import math
from multiprocessing import Pool

import torch
import torch.nn.functional as F

import os
FOCAL = float(os.environ.get("FOCAL", "0"))

from tinyllm import TinyLM, make_dataset, n_params, targets, evaluate


def load_teacher_logits(path, data):
    ck = torch.load(path)
    t = TinyLM(**ck["cfg"])
    t.load_state_dict(ck["state"])
    with torch.no_grad():
        return t(data[:, :4])[:, 2:4]


def run(args):
    cfg, seed, steps, lr, save = args[:5]
    defaults = (None, 2.0, 0.5)  # teacher のパス, 蒸留温度, 蒸留損失の重み
    teacher, tau, alpha = tuple(args[5:]) + defaults[len(args) - 5:]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    data = make_dataset()
    y = targets(data)
    model = TinyLM(**cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    t_logits = load_teacher_logits(teacher, data) if teacher else None
    best, best_state = 0.0, None
    for step in range(steps):
        # warmup 2% → cosine decay
        w = min(1.0, step / (0.02 * steps))
        for g in opt.param_groups:
            g["lr"] = lr * w * 0.5 * (1 + math.cos(math.pi * step / steps))
        logits = model(data[:, :4])[:, 2:4]  # 位置 2→T, 位置 3→U を予測
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        if FOCAL > 0:  # focal loss: 正解確率 p が低い (=間違えている) 問題ほど重く
            ce = ce * (1 - torch.exp(-ce)).pow(FOCAL)
        loss = ce.mean()
        if t_logits is not None:  # 知識蒸留: 教師の温度付き分布との KL
            kd = F.kl_div(F.log_softmax(logits / tau, -1), F.softmax(t_logits / tau, -1),
                          reduction="batchmean") * tau * tau
            loss = (1 - alpha) * loss + alpha * kd
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            acc, _ = evaluate(model, data)
            if acc >= best:
                best = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if save:
        torch.save({"cfg": cfg, "state": best_state, "acc": best}, save.format(seed=seed))
    return seed, best, loss.item()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cfg")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--save", default="")
    a = p.parse_args()
    cfg = json.loads(a.cfg)
    print("params:", n_params(TinyLM(**cfg)), cfg)
    with Pool(min(a.seeds, 12)) as pool:
        res = pool.map(run, [(cfg, s, a.steps, a.lr, a.save) for s in range(a.seeds)])
    for s, acc, loss in sorted(res, key=lambda r: -r[1]):
        print(f"seed={s} acc={acc:.4f} loss={loss:.4f}")
