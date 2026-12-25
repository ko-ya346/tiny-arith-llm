"""vmap で同じ構成のモデルを N 個 (seed 違い) 同時に学習する。

usage: uv run python batch_train.py '<cfg json>' --n 256 --steps 20000 --lr 0.02 --save ckpt/best.pt
"""
import argparse
import json
import math

import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from tinyllm import TinyLM, make_dataset, n_params, targets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cfg")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", default="")
    a = p.parse_args()
    cfg = json.loads(a.cfg)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)

    data = make_dataset()
    y = targets(data)
    models = [TinyLM(**cfg) for _ in range(a.n)]
    params, buffers = stack_module_state(models)
    base = TinyLM(**cfg).to("meta")
    print("params/model:", n_params(models[0]), cfg, flush=True)

    def fwd(p, b, x):
        return functional_call(base, (p, b), (x,))

    batched = vmap(fwd, in_dims=(0, 0, None))
    leaves = [v.requires_grad_() for v in params.values()]
    opt = torch.optim.Adam(leaves, lr=a.lr)
    x_in = data[:, :4]

    def accuracy():
        with torch.no_grad():
            lg = batched(params, buffers, x_in)[:, :, 2:4]  # (N, 問題数, 2, 出力語彙)
            pred = lg.argmax(-1)
            # 教師強制での両トークン正解 = 貪欲生成での完全一致 (T を外せばどのみち不正解)
            return (pred == y[None]).all(-1).float().mean(-1)

    best_acc = torch.zeros(a.n)
    best_state = {k: v.detach().clone() for k, v in params.items()}
    for step in range(a.steps):
        w = min(1.0, step / (0.02 * a.steps))
        for g in opt.param_groups:
            g["lr"] = a.lr * w * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        lg = batched(params, buffers, x_in)[:, :, 2:4]
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.repeat(a.n, 1, 1).reshape(-1),
                               reduction="sum") / y.numel()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            acc = accuracy()
            better = acc >= best_acc
            best_acc = torch.where(better, acc, best_acc)
            for k, v in params.items():
                best_state[k][better] = v.detach()[better]
            if step % 5000 == 0 or step == a.steps - 1:
                top = best_acc.sort(descending=True).values[:5].tolist()
                print(f"step {step} top5 {[round(t, 4) for t in top]} "
                      f"n>=0.99: {(best_acc >= 0.99).sum().item()}", flush=True)

    i = best_acc.argmax().item()
    print("best model idx", i, "acc", best_acc[i].item())
    hist = torch.histc(best_acc, bins=10, min=0, max=1)
    print("acc histogram (0.0-1.0, 10 bins):", hist.int().tolist())
    if a.save:
        state = {k: v[i].clone() for k, v in best_state.items()}
        state.update({k: v[i].clone() for k, v in buffers.items()})
        torch.save({"cfg": cfg, "state": state, "acc": best_acc[i].item()}, a.save)


if __name__ == "__main__":
    main()
