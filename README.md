# tiny-arith-llm

パラメータ 50 個の Transformer で、1 桁同士の足し算（0+0〜9+9 の全 100 問）を正解率 100% で解きます。
答えは LLM と同じ次トークン予測で、十の位、一の位の順に 1 トークンずつ生成します。

```
7 + 8 → 「1」を予測 → 「5」を予測 → 15
```

## 使い方

[uv](https://docs.astral.sh/uv/) が必要です。

```bash
uv sync

# 対話モード (3+5 のように入力。終了は Ctrl-D)
uv run python chat.py ckpt/add50.pt

# 1 問だけ解く / 全問検証 / 重みを全部表示
uv run python chat.py ckpt/add50.pt "7+8"
uv run python chat.py ckpt/add50.pt --check
uv run python chat.py ckpt/add50.pt --show

# 内部の解析 (埋め込みの角度、注意の重み、残差の推移)
uv run python analyze_add.py
```

## モデル構成 (50 パラメータ)

| 部品 | 形 | パラ数 |
|---|---|---|
| 埋め込み (入出力で共有) | 11 × 2 | 22 |
| 注意 q, k (定数ベクトル + RoPE。注意の重みは位置だけで決まる) | 2 ヘッド × 2 × 2 | 8 |
| 注意 W_OV (V と O を 1 枚に統合) | 2 ヘッド × 2 × 2 | 8 |
| bilinear MLP | 2→4, 2→2 | 12 |

## 学習し直す

```bash
OPS="+" uv run python train.py '{"d":2,"qk":"pos","n_heads":2,"ov":"full","mlp":"bilinear","hidden":2}' \
    --seeds 8 --steps 8000 --lr 0.03 --save 'ckpt/my_{seed}.pt'
```

100% に届くのは seed 8 個のうち 1〜2 個程度です。
`chat.py` で使うときは、チェックポイントに演算の情報を書き足してください。

```bash
uv run python -c "import torch; c=torch.load('ckpt/my_2.pt'); c['ops']='+'; torch.save(c,'ckpt/my_2.pt')"
```

`OPS` を省略すると四則演算 (390 問) で学習します。四則演算は 168 パラで 99.5% に届きましたが、100 パラ以下では 87.7% が最高でした。

## ファイル

| ファイル | 内容 |
|---|---|
| `tinyllm.py` | モデル定義とデータセット |
| `train.py` | 学習 (seed を並列で回す) |
| `batch_train.py` | vmap で数百 seed を一括学習 |
| `sweep.py` | 複数構成 × 複数 seed の探索 |
| `diag.py` | 演算ごと・桁ごとの正解率 |
| `chat.py` | 推論 |
| `analyze_add.py` | 足し算モデルの内部解析 |
