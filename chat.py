"""学習済みの小さな LM で計算する。

usage:
  uv run python chat.py ckpt/add50.pt            # 対話モード ("3+5" のように入力)
  uv run python chat.py ckpt/add50.pt "7+8"      # 1 問だけ
  uv run python chat.py ckpt/add50.pt --check    # 全問題で検証
  uv run python chat.py ckpt/add50.pt --show     # 重みを全部表示
"""
import os
import sys

import torch

ckpt_path = sys.argv[1]
ck = torch.load(ckpt_path)
# 語彙はチェックポイントの演算に合わせる (tinyllm の import 前に設定する必要がある)
os.environ["OPS"] = ck.get("ops", "+-*/")

from tinyllm import TinyLM, STOI, VOCAB, OUT_TOKENS, OPS, make_dataset, evaluate, n_params  # noqa: E402

model = TinyLM(**ck["cfg"])
model.load_state_dict(ck["state"])
model.eval()


def generate(a, op, b):
    """a op b を入れて、答えのトークンを 1 つずつ生成する (次トークン予測 ×2)。"""
    seq = [STOI[str(a)], STOI[op], STOI[str(b)]]
    steps = []
    for _ in range(2):
        with torch.no_grad():
            probs = model(torch.tensor([seq]))[0, -1].softmax(-1)
        i = probs.argmax().item()
        steps.append((OUT_TOKENS[i], probs[i].item()))
        seq.append(STOI[OUT_TOKENS[i]])
    tens, ones = steps[0][0], steps[1][0]
    answer = f"-{ones}" if tens == "-" else str(int(tens + ones))
    return answer, steps


def parse(text):
    text = "".join(text.split())  # 空白・改行を除去
    for i, ch in enumerate(text):
        if i > 0 and ch in OPS:
            a, b = text[:i], text[i + 1:]
            if len(a) == 1 and len(b) == 1 and a.isdigit() and b.isdigit():
                return int(a), ch, int(b)
    raise ValueError(f"1 桁同士の式を入力してください (使える演算: {' '.join(OPS)})")


def solve(text):
    a, op, b = parse(text)
    answer, steps = generate(a, op, b)
    detail = ", ".join(f"'{t}' ({p:.1%})" for t, p in steps)
    print(f"{a}{op}{b} = {answer}    生成トークン: {detail}")


if __name__ == "__main__":
    print(f"model: {ckpt_path}  params={n_params(model)}  演算={' '.join(OPS)}")
    args = sys.argv[2:]
    if args == ["--check"]:
        acc, ok = evaluate(model, make_dataset())
        print(f"全 {len(ok)} 問の正解率: {acc:.2%}  (不正解 {int((~ok).sum())} 問)")
    elif args == ["--show"]:
        for name, p in model.state_dict().items():
            if name != "out_ids":
                print(f"{name} {tuple(p.shape)}\n{p.numpy().round(3)}")
    elif args:
        solve(args[0])
    else:
        print("式を入力 (例: 3+5)。終了は Ctrl-D")
        for line in sys.stdin:
            if line.strip():
                try:
                    solve(line)
                except ValueError as e:
                    print(e)
