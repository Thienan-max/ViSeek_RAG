# -*- coding: utf-8 -*-
"""Đo quy tắc "mâu thuẫn chắc chắn" (recommender.check_consistency) với nhiều ngưỡng conf.

  hợp lệ     : ảnh sản phẩm i + chữ đúng (tên đầy đủ / tên danh mục ngắn)
  mâu thuẫn  : ảnh i + chữ của sản phẩm thuộc nhóm ngành gốc KHÁC
  chỉ thuộc tính: ảnh i + chữ không nói về ngành nào (màu, size, giá...); mong muốn: KHÔNG bị từ chối
Ra reports/phase5_mismatch_rule.json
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
N = 1500
P = rs.choice(len(rows), N, replace=False)
tops = np.array([kg.top(i) for i in range(len(rows))])
Q = np.array([next(int(j) for j in iter(lambda: rs.randint(len(rows)), None) if tops[j] != tops[i]) for i in P])
cache = {}
def short_vec(idx):
    n = kg.cat_name[kg.leaf(idx)]
    if n not in cache: cache[n] = rec.encode_text(n)
    return cache[n]

ATTR = ["màu đen", "màu nâu", "màu trắng", "giá rẻ", "chính hãng", "hàng mới", "size L", "size 42", "cao cấp",
        "loại tốt", "giảm giá", "bản mới nhất", "hàng nhập khẩu", "bảo hành 12 tháng", "đẹp", "màu đỏ", "freeship"]
attr_vecs = [rec.encode_text(t) for t in ATTR]

def reject_rate(text_vecs, conf):
    return float(np.mean([rec.check_consistency(t, img_all[i], conf=conf, exclude=int(i))["conflict"] for t, i in zip(text_vecs, P)]))

sets = {
    "hop_le_ten_day_du": [txt_all[i] for i in P],
    "hop_le_danh_muc_ngan": [short_vec(i) for i in P],
    "mau_thuan_ten_day_du": [txt_all[j] for j in Q],
    "mau_thuan_danh_muc_ngan": [short_vec(j) for j in Q],
    "chi_thuoc_tinh": [attr_vecs[n % len(attr_vecs)] for n in range(N)],
}
res = {}
for conf in (0.4, 0.5, 0.6, 0.7, 0.8):
    res[f"conf={conf}"] = {k: round(100 * reject_rate(v, conf), 1) for k, v in sets.items()}
    print(f"conf={conf}: tỉ lệ BỊ TỪ CHỐI (%) ->", res[f"conf={conf}"], flush=True)
json.dump(res, open(os.path.join(ROOT, "reports", "phase5_mismatch_rule.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
