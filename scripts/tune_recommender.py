# -*- coding: utf-8 -*-
"""Tinh chỉnh bước hợp nhất xếp hạng và điều chỉnh bằng KG của recommender.py.

Không có tập truy vấn thật có gán nhãn, nên dùng hai bài kiểm tra thay thế (proxy), đều đo P@10
(tỉ lệ top-10 cùng danh mục với truy vấn):
  - Text : truy vấn = tên category lá ngắn (vd "Giày boots nam cổ cao"), 300 category có >=10 sản phẩm
  - Ảnh  : truy vấn = ảnh của 1000 sản phẩm ngẫu nhiên, loại chính nó khỏi kết quả
Hạn chế: nhãn category của Tiki có nhiễu; truy vấn category ngắn hơn truy vấn người dùng thật.

    python scripts/tune_recommender.py
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recommender import Recommender, ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rec = Recommender()
kg, rows = rec.kg, rec.rows
img_all = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))

# --- bộ truy vấn ---
rs = np.random.RandomState(0)
leaves = [c for c, v in kg.by_leaf.items() if len(v) >= 10 and kg.cat_name.get(c)]
leaves = [leaves[i] for i in rs.choice(len(leaves), min(300, len(leaves)), replace=False)]
text_q = [(kg.cat_name[c], c) for c in leaves]
text_vecs = [rec.encode_text(t) for t, _ in text_q]
img_ids = rs.choice(len(rows), 1000, replace=False)
print(f"truy vấn text: {len(text_q)} category | truy vấn ảnh: {len(img_ids)}", flush=True)


def p10(cands, want_leaf, want_top):
    top = [j for j, _ in cands[:10]]
    return (np.mean([kg.leaf(j) == want_leaf for j in top]), np.mean([kg.top(j) == want_top for j in top]))


def eval_text(**kw):
    r = [p10(rec.retrieve_vectors(text_vec=v, **kw), c, kg.chain[kg.by_leaf[c][0]][0]) for v, (_, c) in zip(text_vecs, text_q)]
    return [round(100 * float(x), 2) for x in np.mean(r, axis=0)]


def eval_img(**kw):
    r = [p10(rec.retrieve_vectors(image_vec=img_all[i], exclude=[i], **kw), kg.leaf(i), kg.top(i)) for i in img_ids]
    return [round(100 * float(x), 2) for x in np.mean(r, axis=0)]


res = {"fusion": {}, "kg_rerank": {}}
print("\n== Hợp nhất xếp hạng (RRF), chưa dùng KG ==", flush=True)
for name, w in (("t2i", {"t2i": 1, "t2t": 0}), ("t2t", {"t2i": 0, "t2t": 1}), ("t2i+t2t", {"t2i": 1, "t2t": 1})):
    res["fusion"][f"text:{name}"] = eval_text(weights={"i2i": 0, "i2t": 0, **w}); print(f"text  {name:8s} P@10 [lá, nhóm]: {res['fusion'][f'text:{name}']}", flush=True)
for name, w in (("i2i", {"i2i": 1, "i2t": 0}), ("i2t", {"i2i": 0, "i2t": 1}), ("i2i+i2t", {"i2i": 1, "i2t": 1})):
    res["fusion"][f"image:{name}"] = eval_img(weights={"t2i": 0, "t2t": 0, **w}); print(f"ảnh   {name:8s} P@10 [lá, nhóm]: {res['fusion'][f'image:{name}']}", flush=True)

print("\n== Điều chỉnh bằng độ đồng thuận danh mục (KG), dùng t2i+t2t và i2i+i2t ==", flush=True)
best = None
for lam in (0, 1, 2, 4):
    for mu in (0, 1, 2, 4):
        t, i = eval_text(lam=lam, mu=mu), eval_img(lam=lam, mu=mu)
        res["kg_rerank"][f"lam={lam},mu={mu}"] = {"text": t, "image": i}
        score = (t[0] + i[0]) / 2
        print(f"lam={lam} mu={mu}: text {t} | ảnh {i} | TB lá {score:.2f}", flush=True)
        if best is None or score > best[0]:
            best = (score, lam, mu)
res["best_lam_mu"] = {"lam": best[1], "mu": best[2], "mean_leaf_P10": round(best[0], 2)}
print("\nTốt nhất theo P@10 lá trung bình:", res["best_lam_mu"])
json.dump(res, open(os.path.join(ROOT, "reports", "phase4_tuning.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
