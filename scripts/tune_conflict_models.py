# -*- coding: utf-8 -*-
"""ViSeek v3: chọn ngưỡng 'mâu thuẫn ảnh-chữ' (conf) riêng cho từng model chữ, trên sản phẩm tập VAL fine-tune.
Tiêu chí như GĐ 5: từ chối nhầm (hợp lệ + chỉ thuộc tính) <= 5%, trong đó chọn conf bắt mâu thuẫn nhiều nhất.
    python -X utf8 scripts/tune_conflict_models.py      -> reports/v3_conflict_conf.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recommender import ROOT, Recommender
rec = Recommender(); kg, rows = rec.kg, rec.rows; N = len(rows)
val = np.array(json.load(open(os.path.join(ROOT, "data", "finetune", "split.json")))["val"])[:1000]
img = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))
tops = np.array([kg.top(i) for i in range(N)]); rs = np.random.RandomState(7)
other = np.array([next(int(j) for j in iter(lambda: rs.randint(N), None) if tops[j] != tops[i]) for i in val])
ATTR = ["màu đen", "màu nâu", "màu trắng", "giá rẻ", "chính hãng", "hàng mới", "size L", "size 42", "cao cấp",
        "loại tốt", "giảm giá", "bản mới nhất", "hàng nhập khẩu", "bảo hành 12 tháng", "đẹp", "màu đỏ", "freeship"]
res = {}
for m in rec.text_models:
    c = {}; v = lambda t: c.setdefault(t, rec.encode_text(t, m))
    sets = {"hop_le_ten": [(v(rows[i]["name"]), i) for i in val],
            "hop_le_ngan": [(v(kg.cat_name[kg.leaf(i)]), i) for i in val],
            "thuoc_tinh": [(v(ATTR[n % len(ATTR)]), i) for n, i in enumerate(val)],
            "mau_thuan_ten": [(v(rows[j]["name"]), i) for i, j in zip(val, other)],
            "mau_thuan_ngan": [(v(kg.cat_name[kg.leaf(j)]), i) for i, j in zip(val, other)]}
    res[m] = {}
    for conf in (0.6, 0.7, 0.8, 0.9, 1.0):
        res[m][conf] = {k: 100 * float(np.mean([rec.check_consistency(t, img[i], conf=conf, exclude=int(i))["conflict"] for t, i in s]))
                        for k, s in sets.items()}
        print(m, conf, {k: round(x, 1) for k, x in res[m][conf].items()}, flush=True)
    ok = [cf for cf, r in res[m].items() if max(r["hop_le_ten"], r["hop_le_ngan"], r["thuoc_tinh"]) <= 5.0]
    res[m]["chon"] = max(ok, key=lambda cf: res[m][cf]["mau_thuan_ten"] + res[m][cf]["mau_thuan_ngan"]) if ok else None
    print(m, "-> chọn conf", res[m]["chon"], flush=True)
json.dump(res, open(os.path.join(ROOT, "reports", "v3_conflict_conf.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
