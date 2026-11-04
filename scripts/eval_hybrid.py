# -*- coding: utf-8 -*-
"""So sánh dense thuần, BM25 thuần và hybrid (RRF) với nhiều trọng số BM25. Ra reports/phase6_hybrid.json

Tập truy vấn:
  ma_model : "<thương hiệu> <mã model>" (vd "Logitech M650"); đúng nếu tên sản phẩm chứa mã đó
  thong_so : "<tên danh mục> <thông số có đơn vị>" (vd "Nồi chiên 5l"); đúng nếu tên chứa thông số đó
  ngu_nghia: tên danh mục lá (có dấu / không dấu); đo P@10 cùng danh mục (như tune_recommender.py)

Lưu ý: truy vấn ma_model và thong_so được sinh từ chính tên sản phẩm nên có lợi cho tìm theo từ khoá;
đây là thước đo cho tình huống người dùng GÕ mã model hoặc thông số, không phải cho mọi truy vấn.
"""
import json, os, re, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents
from query_parse import parse_specs, specs_match
from recommender import Recommender, ROOT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

rec = Recommender(); kg, rows = rec.kg, rec.rows
norm = [strip_accents(r["name"]) for r in rows]
UNIT = re.compile(r"^\d+(\.\d+)?(ml|l|g|kg|mah|w|gb|tb|cm|mm|inch|m|v|hz|mp)$")
tok_docs = [set(re.findall(r"[a-z0-9]+", n)) for n in norm]
df = {}
for s in tok_docs:
    for t in s:
        df[t] = df.get(t, 0) + 1

rs = np.random.RandomState(11)
codes, specs, spec_leaf = [], [], {}
for i in rs.permutation(len(rows)):
    for t in sorted(tok_docs[i]):  # sorted: kết quả tất định, không phụ thuộc thứ tự băm của set
        if len(t) < 3 or not re.search(r"[a-z]", t) or not re.search(r"\d", t) or df[t] > 20:
            continue
        r = rows[i]
        if UNIT.match(t):
            continue
        if r["brand_name"] != "No Brand":
            codes.append((f"{r['brand_name']} {t}", t)); break
    for t in sorted(tok_docs[i]):
        if UNIT.match(t) and 3 <= df[t] <= 400:
            specs.append((f"{kg.cat_name[kg.leaf(i)]} {t}", t)); spec_leaf[f"{kg.cat_name[kg.leaf(i)]} {t}"] = kg.leaf(i); break
    if len(codes) >= 300 and len(specs) >= 300:
        break
seen = set(); codes = [(q, c) for q, c in codes if not (c in seen or seen.add(c))][:300]
seen = set(); specs = [(q, c) for q, c in specs if not (c in seen or seen.add(c))][:300]
print(f"truy vấn mã model: {len(codes)} | thông số: {len(specs)}", flush=True)

rs0 = np.random.RandomState(0)  # cùng cách chọn category như tune_recommender.py
leaves = [c for c, v in kg.by_leaf.items() if len(v) >= 10 and kg.cat_name.get(c)]
leaves = [leaves[i] for i in rs0.choice(len(leaves), min(300, len(leaves)), replace=False)]
sem = [(kg.cat_name[c], c) for c in leaves]

vec_cache = {}
def vec(q):
    if q not in vec_cache: vec_cache[q] = rec.encode_text(q)
    return vec_cache[q]

CONFIGS = {"dense_thuan": {"bm25": 0.0}, "hybrid_0.5": {"bm25": 0.5}, "hybrid_1": {"bm25": 1.0},
           "hybrid_2": {"bm25": 2.0}, "bm25_thuan": {"t2i": 0, "t2t": 0, "bm25": 1.0}}
OUT_NAME = "phase6_hybrid.json"
if len(sys.argv) > 1 and sys.argv[1] == "final":  # bộ cấu hình dùng trong báo cáo, một lần chạy tất định
    CONFIGS = {"dense_thuan": {"bm25": 0.0}, "hybrid_2": {"bm25": 2.0}, "hybrid_6": {"bm25": 6.0},
               "hybrid_auto": {"bm25": "auto"}, "bm25_thuan": {"t2i": 0, "t2t": 0, "bm25": 1.0}}
    OUT_NAME = "phase6_hybrid_final.json"
elif len(sys.argv) > 1 and sys.argv[1] == "rerank":  # GĐ 8: xếp lại hạng theo mã model / thông số (A2, A3)
    CONFIGS = {"hybrid_auto": {"bm25": "auto", "exact_code": False, "spec_rerank": False},
               "+ma_model": {"bm25": "auto", "exact_code": True, "spec_rerank": False},
               "+thong_so_khong_chot": {"bm25": "auto", "exact_code": False, "spec_rerank": "no_guard"},
               "+thong_so": {"bm25": "auto", "exact_code": False, "spec_rerank": True},
               "+ca_hai": {"bm25": "auto", "exact_code": True, "spec_rerank": True},
               "bm25_thuan": {"t2i": 0, "t2t": 0, "bm25": 1.0, "exact_code": False, "spec_rerank": False}}
    OUT_NAME = "phase8_rerank.json"
elif len(sys.argv) > 1:  # quét trọng số: python scripts/eval_hybrid.py 3 4 6 8
    CONFIGS = {f"hybrid_{w}": {"bm25": ("auto" if w == "auto" else float(w))} for w in sys.argv[1:]}
    OUT_NAME = "phase6_hybrid_sweep.json"

FLAGS = ("exact_code", "spec_rerank")
def run(q, cfg):
    """cfg trộn trọng số và cờ; cấu hình cũ (không có cờ) chạy như GĐ 6, tức tắt cả hai bước xếp lại hạng."""
    kw = {f: cfg.get(f, False) for f in FLAGS}
    w = {k: v for k, v in cfg.items() if k not in FLAGS}
    return [j for j, _ in rec.retrieve_vectors(text_vec=vec(q), text=q, weights=w, **kw)[:10]]

def has_token(i, tok):
    return tok in tok_docs[i]

def eval_lexical(qs, spec=False):
    out = {}
    for name, w in CONFIGS.items():
        h1 = h5 = mrr = ps = pl = 0
        for q, code in qs:
            res = run(q, w)
            rank = next((r + 1 for r, j in enumerate(res) if has_token(j, code)), None)
            h1 += rank == 1; h5 += bool(rank and rank <= 5); mrr += (1 / rank) if rank else 0
            if spec and res:  # thông số đúng theo bộ parse (chấp nhận "5 lít", "5.0L") và đúng danh mục lá
                qs_ = parse_specs(code)
                ps += np.mean([specs_match(qs_, parse_specs(rows[j]["name"])) == 1 for j in res])
                pl += np.mean([kg.leaf(j) == spec_leaf[q] for j in res])
        n = len(qs)
        out[name] = {"hit@1": round(100 * h1 / n, 1), "hit@5": round(100 * h5 / n, 1), "MRR@10": round(mrr / n, 3)}
        if spec:
            out[name].update({"P@10_dung_thong_so": round(float(100 * ps / n), 2), "P@10_la": round(float(100 * pl / n), 2)})
    return out

def eval_semantic(strip):
    out = {}
    for name, w in CONFIGS.items():
        pl = pg = 0
        for q, c in sem:
            qq = strip_accents(q) if strip else q
            top = run(qq, w)
            if top:  # BM25 thuần có thể không trả kết quả khi không từ nào có trong từ điển
                pl += np.mean([kg.leaf(j) == c for j in top]); pg += np.mean([kg.top(j) == kg.top(kg.by_leaf[c][0]) for j in top])
        out[name] = {"P@10_la": round(float(100 * pl / len(sem)), 2), "P@10_nhom": round(float(100 * pg / len(sem)), 2)}
    return out

res = {"n": {"ma_model": len(codes), "thong_so": len(specs), "ngu_nghia": len(sem)}}
for key, fn in (("ma_model", lambda: eval_lexical(codes)), ("thong_so", lambda: eval_lexical(specs, spec=True)),
                ("ngu_nghia_co_dau", lambda: eval_semantic(False)), ("ngu_nghia_khong_dau", lambda: eval_semantic(True))):
    res[key] = fn()
    print(f"\n== {key} ==", flush=True)
    for cfg, v in res[key].items():
        print(f"  {cfg:12s} {v}", flush=True)
json.dump(res, open(os.path.join(ROOT, "reports", OUT_NAME), "w", encoding="utf-8"), ensure_ascii=False, indent=2,
          default=float)
