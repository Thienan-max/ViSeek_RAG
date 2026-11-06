# -*- coding: utf-8 -*-
"""Fine-tune bước 1: chia train/val/test THEO NHÓM gần trùng để tránh rò rỉ.

Hai sản phẩm cùng nhóm nếu: ảnh gần trùng (cos ảnh-ảnh >= --img_thr, theo embedding LAION có sẵn)
HOẶC tên trùng sau khi bỏ dấu, viết thường, gộp khoảng trắng. Nhóm = thành phần liên thông (union-find).
Cả nhóm vào cùng một tập. Test/val được rút theo nhóm cho tới khi đủ số sản phẩm.

    python -X utf8 scripts/ft_split.py
Ra: data/finetune/split.json  {"train": [chỉ số dòng], "val": [...], "test": [...], "stats": {...}}
"""
import argparse, json, os, re, sys, time

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--img_thr", type=float, default=0.95)
ap.add_argument("--n_test", type=int, default=5000)
ap.add_argument("--n_val", type=int, default=2000)
ap.add_argument("--seed", type=int, default=2026)
args = ap.parse_args()

rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"), encoding="utf-8") if l.strip()]
img = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))
N = len(rows); assert img.shape[0] == N

parent = np.arange(N)
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    a, b = find(a), find(b)
    if a != b: parent[max(a, b)] = min(a, b)

# 1) tên trùng sau chuẩn hoá
by_name, n_name = {}, 0
for i, r in enumerate(rows):
    k = re.sub(r"\s+", " ", strip_accents(r["name"]).lower()).strip()
    if k in by_name: union(by_name[k], i); n_name += 1
    else: by_name[k] = i

# 2) ảnh gần trùng
t = time.time()
index = faiss.IndexFlatIP(img.shape[1]); index.add(img)
n_img = 0
for lo in range(0, N, 4096):
    lims, D, I = index.range_search(img[lo:lo + 4096], args.img_thr)
    for q in range(len(lims) - 1):
        for j in I[lims[q]:lims[q + 1]]:
            if j != lo + q: union(lo + q, int(j)); n_img += 1
print(f"cặp ảnh cos>={args.img_thr}: {n_img // 2:,} ({time.time() - t:.0f}s); tên trùng: {n_name:,}", flush=True)

roots = np.array([find(i) for i in range(N)])
groups = {}
for i, g in enumerate(roots): groups.setdefault(int(g), []).append(i)
sizes = np.array([len(v) for v in groups.values()])
print(f"{len(groups):,} nhóm; lớn nhất {sizes.max()}; nhóm >1 sp: {(sizes > 1).sum():,} chứa {sizes[sizes > 1].sum():,} sp", flush=True)

rs = np.random.RandomState(args.seed)
keys = list(groups); rs.shuffle(keys)
test, val, train = [], [], []
for k in keys:
    g = groups[k]
    if len(g) > 50: train += g; continue          # nhóm khổng lồ (ảnh placeholder...) chỉ để train
    if len(test) < args.n_test: test += g
    elif len(val) < args.n_val: val += g
    else: train += g

# kiểm tra không rò rỉ
assert not (set(test) & set(train)) and not (set(val) & set(train)) and not (set(test) & set(val))
gt = {int(roots[i]) for i in test}; gtr = {int(roots[i]) for i in train}
assert not (gt & gtr)
stats = dict(N=N, train=len(train), val=len(val), test=len(test), groups=len(groups),
             max_group=int(sizes.max()), img_thr=args.img_thr, seed=args.seed,
             img_pairs=n_img // 2, name_dups=n_name)
print(stats)
os.makedirs(os.path.join(ROOT, "data", "finetune"), exist_ok=True)
json.dump(dict(train=sorted(train), val=sorted(val), test=sorted(test), stats=stats),
          open(os.path.join(ROOT, "data", "finetune", "split.json"), "w"))
