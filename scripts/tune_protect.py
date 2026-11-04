# -*- coding: utf-8 -*-
"""Đo ảnh hưởng của tham số protect (giữ nguyên top-m trước khi KG điều chỉnh) lên P@10 thay thế.
Dùng cùng bộ truy vấn với tune_recommender.py (seed 0). Ra reports/phase4_protect.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recommender import Recommender, ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rec = Recommender(); kg, rows = rec.kg, rec.rows
img_all = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))
rs = np.random.RandomState(0)  # giống tune_recommender.py
leaves = [c for c, v in kg.by_leaf.items() if len(v) >= 10 and kg.cat_name.get(c)]
leaves = [leaves[i] for i in rs.choice(len(leaves), min(300, len(leaves)), replace=False)]
text_vecs = [(rec.encode_text(kg.cat_name[c]), c) for c in leaves]
img_ids = rs.choice(len(rows), 1000, replace=False)


def p10(cands, leaf, top):
    t = [j for j, _ in cands[:10]]
    return np.mean([kg.leaf(j) == leaf for j in t]), np.mean([kg.top(j) == top for j in t])


res = {}
for protect in (0, 1, 3, 5):
    kw = dict(lam=2, mu=1, protect=protect)
    t = np.mean([p10(rec.retrieve_vectors(text_vec=v, **kw), c, kg.top(kg.by_leaf[c][0])) for v, c in text_vecs], axis=0)
    i = np.mean([p10(rec.retrieve_vectors(image_vec=img_all[x], exclude=[x], **kw), kg.leaf(x), kg.top(x)) for x in img_ids], axis=0)
    res[f"protect={protect}"] = {"text": [round(100 * float(a), 2) for a in t], "image": [round(100 * float(a), 2) for a in i]}
    print(f"protect={protect}: text [lá, nhóm] {res[f'protect={protect}']['text']} | ảnh {res[f'protect={protect}']['image']}", flush=True)
# mốc so sánh: không dùng KG
t0 = np.mean([p10(rec.retrieve_vectors(text_vec=v, lam=0, mu=0), c, kg.top(kg.by_leaf[c][0])) for v, c in text_vecs], axis=0)
i0 = np.mean([p10(rec.retrieve_vectors(image_vec=img_all[x], exclude=[x], lam=0, mu=0), kg.leaf(x), kg.top(x)) for x in img_ids], axis=0)
res["khong_KG"] = {"text": [round(100 * float(a), 2) for a in t0], "image": [round(100 * float(a), 2) for a in i0]}
print("không KG: ", res["khong_KG"])
json.dump(res, open(os.path.join(ROOT, "reports", "phase4_protect.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
