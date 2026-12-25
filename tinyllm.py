"""1 桁同士の計算を次トークン予測で解く極小 Transformer (割り算は整数商)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

# ---- 語彙 ----
# 環境変数 OPS で出題する演算を絞れる (例: OPS="+" で足し算だけ)。語彙も使う演算だけにする。
OPS = list(os.environ.get("OPS", "+-*/"))
# 0-9 は数字。'-' は引き算の演算子と負号を兼用。
VOCAB = [str(i) for i in range(10)] + OPS
STOI = {s: i for i, s in enumerate(VOCAB)}
OUT_TOKENS = [str(i) for i in range(10)] + (["-"] if "-" in OPS else [])  # 出力に現れるトークン


def answer_tokens(a, op, b):
    if op == "+":
        v = a + b
    elif op == "-":
        v = a - b
    elif op == "*":
        v = a * b
    else:
        v = a // b
    # 2 トークン固定: [十の位 or '-', 一の位]
    if v < 0:
        return ["-", str(-v)]
    return [str(v // 10), str(v % 10)]


def make_dataset():
    """全問題 (4 演算なら 390 問) を列挙。系列 = a op b T U。"""
    seqs = []
    for op in OPS:
        for a in range(10):
            for b in range(10):
                if op == "/" and b == 0:
                    continue
                seqs.append([str(a), op, str(b)] + answer_tokens(a, op, b))
    return torch.tensor([[STOI[t] for t in s] for s in seqs])


def rope(x, base=10.0, sign=1.0):
    # x: (B, H, T, Dh)。パラメータ 0 の位置符号化 (位置 t に比例した角度で 2 次元ずつ回転)。
    # Dh が奇数なら最後の 1 次元は回さない。sign=-1 で逆回転。
    B, H, T, Dh = x.shape
    half = Dh // 2
    freqs = base ** (-torch.arange(half, dtype=x.dtype) / max(half, 1))
    ang = sign * torch.arange(T, dtype=x.dtype)[:, None] * freqs[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, rest], -1)


def rmsnorm(x):
    # 重みなし RMSNorm (パラメータ 0)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


class Block(nn.Module):
    def __init__(self, d, n_heads, d_head, mlp, hidden, rope_base, ov, qk, vrope, norm, dv, mlp_bias):
        super().__init__()
        self.h, self.dh, self.rope_base, self.ov = n_heads, d_head, rope_base, ov
        self.dv = dv or d_head  # 値ベクトルの次元 (qk とは別に指定可)
        self.qkmode, self.vrope, self.norm = qk, vrope, norm
        if qk == "pos":  # q, k を入力に依らない定数にする → 注意は相対位置だけで決まる
            self.q0 = nn.Parameter(torch.randn(n_heads, d_head))
            self.k0 = nn.Parameter(torch.randn(n_heads, d_head))
        elif qk == "key":  # q は定数, k だけ入力依存 → 「どのトークンか」で注意配分が変わる
            self.q0 = nn.Parameter(torch.randn(n_heads, d_head))
            self.wk = nn.Linear(d, n_heads * d_head, bias=False)
        else:
            self.qk = nn.Linear(d, 2 * n_heads * d_head, bias=False)
        if ov == "full":  # W_O W_V を 1 枚の d×d 行列に統合 (ヘッドごと)
            self.wov = nn.Parameter(torch.randn(n_heads, d, d) / math.sqrt(d))
        else:
            self.v = nn.Linear(d, n_heads * self.dv, bias=False)
            self.o = nn.Linear(n_heads * self.dv, d, bias=False)
        self.mlp = mlp
        if mlp == "relu":
            self.w1 = nn.Linear(d, hidden)
            self.w2 = nn.Linear(hidden, d, bias=False)
        elif mlp == "bilinear":  # GLU 系 (活性化なし)。積を直接作れる
            self.w1 = nn.Linear(d, 2 * hidden, bias=mlp_bias)
            self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        if self.qkmode == "pos":
            q = self.q0[None, :, None, :].expand(B, -1, T, -1)
            k = self.k0[None, :, None, :].expand(B, -1, T, -1)
        elif self.qkmode == "key":
            q = self.q0[None, :, None, :].expand(B, -1, T, -1)
            k = self.wk(x).view(B, T, self.h, self.dh).transpose(1, 2)
        else:
            q, k = self.qk(x).view(B, T, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.rope_base:
            q, k = rope(q, self.rope_base), rope(k, self.rope_base)
        if self.ov == "full":
            v = torch.einsum("btd,hed->bhte", x, self.wov)
        else:
            v = self.v(x).view(B, T, self.h, self.dv).transpose(1, 2)
        if self.vrope:  # 値をキー位置で回転し、出力をクエリ位置で逆回転 (相対位置つき値)
            v = rope(v, self.rope_base)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.vrope:
            att = rope(att, self.rope_base, sign=-1.0)
        if self.ov == "full":
            x = x + att.sum(1)
        else:
            x = x + self.o(att.transpose(1, 2).reshape(B, T, -1))
        h = rmsnorm(x) if self.norm else x
        if self.mlp == "relu":
            x = x + self.w2(F.relu(self.w1(h)))
        elif self.mlp == "bilinear":
            g, u = self.w1(h).chunk(2, -1)
            x = x + self.w2(g * u)
        return x


class TinyLM(nn.Module):
    def __init__(self, d=4, n_layers=1, n_heads=1, d_head=2, mlp="none", hidden=2,
                 rope_base=10.0, ov="split", qk="content", vrope=False, norm=False, dv=None, loops=1, out_bias=False, mlp_bias=False):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d)  # 入出力で共有 (tied)
        self.blocks = nn.ModuleList(
            Block(d, n_heads, d_head, mlp, hidden, rope_base, ov, qk, vrope, norm, dv, mlp_bias) for _ in range(n_layers))
        out_ids = [STOI[t] for t in OUT_TOKENS]
        self.register_buffer("out_ids", torch.tensor(out_ids))
        self.norm = norm
        # 出力 11 トークンごとの logit バイアス (「最も近い中心」型の復号に必要な定数項)
        self.out_bias = nn.Parameter(torch.zeros(len(OUT_TOKENS))) if out_bias else None
        self.loops = loops  # 同じブロック列を何回繰り返すか (重み共有 = パラメータは増えない)

    def forward(self, idx):
        x = self.emb(idx)
        for _ in range(self.loops):
            for blk in self.blocks:
                x = blk(x)
        if self.norm:
            x = rmsnorm(x)
        # 出力は数字と '-' の 11 トークンに限定して tied 埋め込みで logits
        logits = x @ self.emb.weight[self.out_ids].T
        return logits + self.out_bias if self.out_bias is not None else logits


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def targets(data):
    # 出力トークン id (OUT_TOKENS 内の index) に変換
    out_map = {STOI[t]: i for i, t in enumerate(OUT_TOKENS)}
    return data[:, 3:5].clone().apply_(lambda t: out_map[t])


def evaluate(model, data):
    """全問題の完全一致率。T を貪欲生成→その T を入れて U を生成。"""
    model.eval()
    with torch.no_grad():
        x = data[:, :4].clone()
        logits = model(x[:, :3])
        t_pred = model.out_ids[logits[:, 2].argmax(-1)]
        x[:, 3] = t_pred
        u_pred = model.out_ids[model(x)[:, 3].argmax(-1)]
    ok = (t_pred == data[:, 3]) & (u_pred == data[:, 4])
    model.train()
    return ok.float().mean().item(), ok
