"""足し算 50 パラモデルの内部を覗く: 埋め込みの角度、注意の重み、残差の推移。"""
import math, os, torch
os.environ["OPS"] = "+"
from tinyllm import TinyLM, STOI, make_dataset, rope, OUT_TOKENS
import torch.nn.functional as F
ck = torch.load("ckpt/add50.pt"); m = TinyLM(**ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
E = m.emb.weight.detach()
print("== 埋め込み (極座標) ==")
for i, t in enumerate(["0","1","2","3","4","5","6","7","8","9","+"]):
    x, y = E[i]; print(f"{t}: r={math.hypot(x,y):.2f} angle={math.degrees(math.atan2(y,x)):7.1f}°")
blk = m.blocks[0]
T = 4
q = rope(blk.q0[None, :, None, :].expand(1, -1, T, -1).detach(), 10.0)
k = rope(blk.k0[None, :, None, :].expand(1, -1, T, -1).detach(), 10.0)
s = (q @ k.transpose(-1, -2)) / math.sqrt(2)
s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), -1e9)
att = s.softmax(-1)[0]
print("\n== 注意の重み (位置のみで決まる。行=クエリ位置, 列=キー位置 [a, +, b, T]) ==")
for h in range(2):
    print(f"head {h}")
    for qp in (2, 3):
        print(f"  pos{qp}:", [round(v, 3) for v in att[h, qp].tolist()])
print("\n== W_OV の特異値 ==")
for h in range(2):
    print(h, torch.linalg.svdvals(blk.wov[h].detach()).numpy().round(2))
# 残差の推移
d = make_dataset()
with torch.no_grad():
    x = m.emb(d[:, :4])
    B = x.shape[0]
    v = torch.einsum("btd,hed->bhte", x, blk.wov)
    attn_out = torch.einsum("hqk,bhkd->bhqd", att, v)
    x1 = x + attn_out.sum(1)
    g, u = blk.w1(x1).chunk(2, -1)
    x2 = x1 + blk.w2(g * u)
print("\n== 位置2 (十の位を予測) の残差: a+b ごとの平均 ==")
ab = d[:, 0] + d[:, 2]
for sm in range(19):
    k_ = ab == sm
    print(f"a+b={sm:2d}  after_attn={x1[k_,2].mean(0).numpy().round(2)}  final={x2[k_,2].mean(0).numpy().round(2)}  spread={x2[k_,2].std(0).nan_to_num().numpy().round(2)}")
print("\n== 位置2 の最終残差は a+b の関数か? (同じ a+b での散らばり / 全体の散らばり) ==")
print("attn後:", (torch.stack([x1[ab==s_,2].var(0).sum() for s_ in range(19) if (ab==s_).sum()>1]).mean()/x1[:,2].var(0).sum()).item())
print("最終:  ", (torch.stack([x2[ab==s_,2].var(0).sum() for s_ in range(19) if (ab==s_).sum()>1]).mean()/x2[:,2].var(0).sum()).item())
print("\n== 位置3 (一の位を予測): 最終残差の角度 vs 正解の一の位 ==")
for uu in range(10):
    k_ = d[:, 4] == STOI[str(uu)]
    ang = torch.rad2deg(torch.atan2(x2[k_,3,1], x2[k_,3,0]))
    print(f"U={uu}: angle mean={ang.mean():7.1f}° min={ang.min():7.1f} max={ang.max():7.1f}  |x|={x2[k_,3].norm(dim=-1).mean():.1f}")
print("\n== 位置3: 注意後と最終の残差角度を a+b ごとに (T は正解を入れた状態) ==")
for sm in range(19):
    k_ = ab == sm
    a1 = torch.rad2deg(torch.atan2(x1[k_,3,1], x1[k_,3,0])); a2 = torch.rad2deg(torch.atan2(x2[k_,3,1], x2[k_,3,0]))
    print(f"a+b={sm:2d} T={sm//10} U={sm%10}  attn後 angle={a1.mean():7.1f}±{a1.std().nan_to_num():4.1f}  最終 angle={a2.mean():7.1f}±{a2.std().nan_to_num():4.1f}")
print("\n== 位置2: 十の位の logit 差 (1 - 0) を a+b ごとに ==")
with torch.no_grad(): lg = x2 @ E[:10].T
for sm in range(19):
    k_ = ab == sm; diff = lg[k_,2,1]-lg[k_,2,0]
    print(f"a+b={sm:2d}  logit(1)-logit(0): min={diff.min():9.1f} max={diff.max():9.1f}")
