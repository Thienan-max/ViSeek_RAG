# -*- coding: utf-8 -*-
"""Thử nghiệm cơ chế từ chối khi ảnh và chữ nói về hai thứ khác nhau.

Cặp hợp lệ (positive): ảnh của sản phẩm i + chữ mô tả đúng sản phẩm i.
Cặp mâu thuẫn (negative): ảnh của i + chữ của sản phẩm j thuộc NHÓM NGÀNH GỐC KHÁC (27 nhóm).
Chữ có hai dạng: tên đầy đủ của sản phẩm, và tên danh mục lá ngắn (giống cách người dùng gõ).

Tín hiệu:
  S1 = cosine(vector ảnh, vector chữ) trong không gian chung của LAION
  S2 = độ trùng phân bố nhóm ngành giữa top-10 tìm bằng ảnh và top-10 tìm bằng chữ (qua KG)
Ra reports/phase5_mismatch.json
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recommender import Recommender, ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rec = Recommender(); kg, rows = rec.kg, rec.rows
E = os.path.join(ROOT, "data", "embeddings", "laion_xlmr")
img_all, txt_all = np.load(os.path.join(E, "img_all.npy")), np.load(os.path.join(E, "txt_all.npy"))
rs = np.random.RandomState(3)
N = 2000
P = rs.choice(len(rows), N, replace=False)
tops = np.array([kg.top(i) for i in range(len(rows))])
Q = []
for i in P:  # j: sản phẩm thuộc nhóm gốc khác
    while True:
        j = int(rs.randint(len(rows)))
        if tops[j] != tops[i]:
            Q.append(j); break
Q = np.array(Q)

name_cache = {}
def short_vec(idx):
    n = kg.cat_name[kg.leaf(idx)]
    if n not in name_cache:
        name_cache[n] = rec.encode_text(n)
    return name_cache[n]

def group_dist(index, vecs, self_idx=None):
    k = 11 if self_idx is not None else 10
    _, I = index.search(np.ascontiguousarray(vecs.astype(np.float32)), k)
    out = []
    for r, row in enumerate(I):
        row = [x for x in row if self_idx is None or x != self_idx[r]][:10]
        d = {}
        for x in row:
            d[tops[x]] = d.get(tops[x], 0) + 0.1
        out.append(d)
    return out

def overlap(a, b):
    return sum(min(v, b.get(g, 0)) for g, v in a.items())

def auc(pos, neg):  # xác suất điểm hợp lệ > điểm mâu thuẫn
    allv = np.concatenate([pos, neg]); order = allv.argsort().argsort() + 1
    return float((order[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

img_groups = group_dist(rec.idx_img, img_all[P], self_idx=P)
res = {"n_pairs": N}
for kind in ("full", "short"):
    tv_pos = txt_all[P] if kind == "full" else np.stack([short_vec(i) for i in P])
    tv_neg = txt_all[Q] if kind == "full" else np.stack([short_vec(j) for j in Q])
    s1p, s1n = (img_all[P] * tv_pos).sum(1), (img_all[P] * tv_neg).sum(1)
    gp, gn = group_dist(rec.idx_img, tv_pos), group_dist(rec.idx_img, tv_neg)
    s2p = np.array([overlap(a, b) for a, b in zip(img_groups, gp)])
    s2n = np.array([overlap(a, b) for a, b in zip(img_groups, gn)])
    out = {"S1_cosine": {"auc": round(auc(s1p, s1n), 4), "median_hop_le": round(float(np.median(s1p)), 3),
                         "median_mau_thuan": round(float(np.median(s1n)), 3)},
           "S2_group_overlap": {"auc": round(auc(s2p, s2n), 4), "median_hop_le": round(float(np.median(s2p)), 2),
                                "median_mau_thuan": round(float(np.median(s2n)), 2)}}
    # Tổ hợp: điểm = z(S1)+z(S2), z-score theo toàn bộ mẫu
    z = lambda a, ref: (a - ref.mean()) / ref.std()
    s1all, s2all = np.concatenate([s1p, s1n]), np.concatenate([s2p, s2n])
    cp, cn = z(s1p, s1all) + z(s2p, s2all), z(s1n, s1all) + z(s2n, s2all)
    out["combo"] = {"auc": round(auc(cp, cn), 4)}
    # ngưỡng sao cho từ chối nhầm <= 5% / 10% cặp hợp lệ
    for name, p, n in (("S1_cosine", s1p, s1n), ("S2_group_overlap", s2p, s2n), ("combo", cp, cn)):
        for frr in (0.05, 0.10):
            t = float(np.quantile(p, frr))
            out.setdefault(name + "_nguong", {})[f"tu_choi_nham_{int(frr * 100)}%"] = {
                "nguong": round(t, 3), "bat_dung_mau_thuan_%": round(100 * float((n < t).mean()), 1)}
    res[kind] = out
    print(kind, json.dumps(out, ensure_ascii=False, indent=1), flush=True)

json.dump(res, open(os.path.join(ROOT, "reports", "phase5_mismatch.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
