# -*- coding: utf-8 -*-
"""ViSeek v3: đánh giá TOÀN BỘ pipeline của app (hybrid BM25 + RRF + KG consensus + luật mã model/thông số)
với từng model chữ, dùng các tham số mặc định đang chạy trong app (không chỉnh lại theo model).

    python -X utf8 scripts/eval_app_models.py
Ra reports/v3_app_models.json

Bộ truy vấn (giống các giai đoạn trước để so được):
  ngu_nghia   : 300 tên danh mục lá (RandomState(0), lá >= 10 sp), có dấu / không dấu -> P@10 cùng lá, cùng nhóm
  ma_model    : "<thương hiệu> <mã>" (RandomState(11), như eval_hybrid.py) -> hit@1
  thong_so    : "<danh mục> <thông số>" -> P@10 đúng thông số
  ten_test    : tên 1,000 sản phẩm thuộc tập TEST fine-tune (không model nào thấy khi train), có dấu / không dấu
                -> hit@1, hit@10 đúng sản phẩm trên 57k
  mau_thuan   : quy tắc từ chối ảnh-chữ mâu thuẫn (conf 0.7) trên 1,000 sản phẩm test
Lưu ý: ma_model/thong_so sinh từ tên sản phẩm của cả kho, gồm cả sản phẩm model fine-tune đã thấy khi train.
"""
import json, os, re, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents
from query_parse import parse_specs, specs_match
import kg as kgmod
from recommender import ROOT, TEXT_MODELS, Recommender, space_of

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# python -X utf8 scripts/eval_app_models.py [--models siglip2_ft ft]   (mặc định: mọi model có trong app)
MODELS = sys.argv[sys.argv.index("--models") + 1:] if "--models" in sys.argv else None
rec = Recommender(text_models=MODELS); kg, rows = rec.kg, rec.rows
N = len(rows)

# ---- bộ truy vấn mã model / thông số: chép nguyên cách sinh của eval_hybrid.py ----
norm = [strip_accents(r["name"]) for r in rows]
UNIT = re.compile(r"^\d+(\.\d+)?(ml|l|g|kg|mah|w|gb|tb|cm|mm|inch|m|v|hz|mp)$")
tok_docs = [set(re.findall(r"[a-z0-9]+", n)) for n in norm]
df = {}
for s in tok_docs:
    for t in s: df[t] = df.get(t, 0) + 1
rs = np.random.RandomState(11)
codes, specs = [], []
for i in rs.permutation(N):
    for t in sorted(tok_docs[i]):
        if len(t) < 3 or not re.search(r"[a-z]", t) or not re.search(r"\d", t) or df[t] > 20: continue
        if UNIT.match(t): continue
        if rows[i]["brand_name"] != "No Brand":
            codes.append((f"{rows[i]['brand_name']} {t}", t)); break
    for t in sorted(tok_docs[i]):
        if UNIT.match(t) and 3 <= df[t] <= 400:
            specs.append((f"{kg.cat_name[kg.leaf(i)]} {t}", t)); break
    if len(codes) >= 300 and len(specs) >= 300: break
seen = set(); codes = [(q, c) for q, c in codes if not (c in seen or seen.add(c))][:300]
seen = set(); specs = [(q, c) for q, c in specs if not (c in seen or seen.add(c))][:300]

rs0 = np.random.RandomState(0)
leaves = [c for c, v in kg.by_leaf.items() if len(v) >= 10 and kg.cat_name.get(c)]
leaves = [leaves[i] for i in rs0.choice(len(leaves), min(300, len(leaves)), replace=False)]

split = json.load(open(os.path.join(ROOT, "data", "finetune", "split.json")))
test = np.random.RandomState(5).choice(split["test"], 1000, replace=False)
img_all = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))
tops = np.array([kg.top(i) for i in range(N)])
rs3 = np.random.RandomState(3)
other = np.array([next(int(j) for j in iter(lambda: rs3.randint(N), None) if tops[j] != tops[i]) for i in test])
ATTR = ["màu đen", "màu nâu", "màu trắng", "giá rẻ", "chính hãng", "hàng mới", "size L", "size 42", "cao cấp",
        "loại tốt", "giảm giá", "bản mới nhất", "hàng nhập khẩu", "bảo hành 12 tháng", "đẹp", "màu đỏ", "freeship"]


def evaluate(m):
    enc_t = []
    cache = {}
    def vec(q):
        if q not in cache:
            t = time.perf_counter(); cache[q] = rec.encode_text(q, m); enc_t.append(time.perf_counter() - t)
        return cache[q]
    def top10(q):
        return [j for j, _ in rec.retrieve_vectors(text_vec=vec(q), text=q, text_model=m)[:10]]
    out = {}
    per_q = {}  # kết quả từng câu, để so cặp hai model (McNemar / đếm thắng-thua)
    t0 = time.perf_counter()
    for strip in (False, True):
        pl = pg = 0
        key = "ngu_nghia_" + ("khong_dau" if strip else "co_dau")
        per_q[key] = []
        for c in leaves:
            q = kg.cat_name[c]; q = strip_accents(q) if strip else q
            r = top10(q)
            per_q[key].append(float(np.mean([kg.leaf(j) == c for j in r])))
            pl += np.mean([kg.leaf(j) == c for j in r]); pg += np.mean([kg.top(j) == kg.top(kg.by_leaf[c][0]) for j in r])
        out["ngu_nghia_" + ("khong_dau" if strip else "co_dau")] = {"P@10_la": 100 * pl / len(leaves), "P@10_nhom": 100 * pg / len(leaves)}
    h1 = 0
    for q, code in codes:
        r = top10(q); h1 += bool(r) and code in tok_docs[r[0]]
    out["ma_model"] = {"hit@1": 100 * h1 / len(codes)}
    ps = 0
    for q, code in specs:
        r = top10(q); qs = parse_specs(code)
        ps += np.mean([specs_match(qs, parse_specs(rows[j]["name"])) == 1 for j in r]) if r else 0
    out["thong_so"] = {"P@10_dung_thong_so": 100 * ps / len(specs)}
    for strip in (False, True):
        h1 = h10 = 0
        for i in test:
            q = strip_accents(rows[i]["name"]) if strip else rows[i]["name"]
            r = top10(q); h1 += bool(r) and r[0] == i; h10 += i in r
            per_q.setdefault("ten_test_" + ("khong_dau" if strip else "co_dau"), []).append(int(bool(r) and r[0] == i))
        out["ten_test_" + ("khong_dau" if strip else "co_dau")] = {"hit@1": 100 * h1 / len(test), "hit@10": 100 * h10 / len(test)}
    out["ma_hoa_chu_ms_tb"] = 1000 * float(np.mean(enc_t))
    out["per_query"] = per_q
    if space_of(m) != "laion":  # cổng mâu thuẫn trong app luôn dùng vector chữ LAION Gốc: không phụ thuộc model này
        out["thoi_gian_danh_gia_s"] = time.perf_counter() - t0
        return out
    # quy tắc mâu thuẫn ảnh-chữ (ngưỡng mặc định của app)
    rej = lambda pairs: 100 * float(np.mean([rec.check_consistency(t, img_all[i], exclude=int(i))["conflict"] for t, i in pairs]))
    short = lambda j: vec(kg.cat_name[kg.leaf(j)])
    out["mau_thuan_conf0.7_ti_le_tu_choi"] = {
        "hop_le_ten_day_du": rej([(vec(rows[i]["name"]), i) for i in test]),
        "hop_le_danh_muc_ngan": rej([(short(i), i) for i in test]),
        "mau_thuan_ten_day_du": rej([(vec(rows[j]["name"]), i) for i, j in zip(test, other)]),
        "mau_thuan_danh_muc_ngan": rej([(short(j), i) for i, j in zip(test, other)]),
        "chi_thuoc_tinh": rej([(vec(ATTR[n % len(ATTR)]), i) for n, i in enumerate(test)])}
    out["thoi_gian_danh_gia_s"] = time.perf_counter() - t0
    return out


res = {"n": {"ngu_nghia": len(leaves), "ma_model": len(codes), "thong_so": len(specs), "ten_test": len(test)}, "models": {}}
for m in (MODELS or rec.text_models):
    res["models"][m] = evaluate(m)
    print(f"\n== {m} ({TEXT_MODELS[m]['label']}) ==", flush=True)
    for k, v in res["models"][m].items():
        if k == "per_query":
            continue
        print(f"  {k}: {json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else round(v, 1)}", flush=True)
# ghi vào thư mục dự án (kgmod.ROOT), không phải ROOT dữ liệu (VISEEK_DATA_ROOT có thể là bản sao chỉ đọc)
OUT = os.path.join(kgmod.ROOT, "reports", "v3_app_models.json" if not MODELS else f"app_models_{'_'.join(MODELS)}.json")
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
print("->", OUT)
