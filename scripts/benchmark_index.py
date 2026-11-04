# -*- coding: utf-8 -*-
"""Đánh giá LAION XLM-R trên toàn danh mục 57k bằng index FAISS đã dựng (build_index.py).

Truy vấn: 5,000 sản phẩm mẫu (RandomState(42), cùng mẫu với eval_screening.py --n 5000).
  A. Giao thức 5,000 ứng viên (so được với baseline): text->ảnh, ảnh->text
  B. Toàn danh mục 57k: text->ảnh với đáp án chính xác (Flat), và độ liên quan theo ngành hàng
     (P@10 theo category lá / nhóm cấp 2) cho text->ảnh, ảnh->ảnh (loại chính nó), ảnh->text
  C. Độ trễ tìm kiếm HNSW

    python scripts/benchmark_index.py
"""
import json, os, sys, time

import faiss, numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = os.path.join(ROOT, "data", "embeddings", "laion_xlmr")
STORE = os.path.join(ROOT, "vector_store")
OUT = os.path.join(ROOT, "reports", "phase3_laion_full.json")

rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"), encoding="utf-8") if l.strip()]
N = len(rows)
img, txt = np.load(os.path.join(EMB, "img_all.npy")), np.load(os.path.join(EMB, "txt_all.npy"))
assert img.shape == (N, 512)
idx = np.random.RandomState(42).choice(N, 5000, replace=False)
leaf = np.array([r["primary_category_name"] for r in rows])
grp = np.array([(r["primary_category_path"].split("/") + ["?"] * 3)[2] for r in rows])


def load_index(name):
    return faiss.deserialize_index(np.frombuffer(open(os.path.join(STORE, name), "rb").read(), dtype=np.uint8))


def strict(q, c):  # q[i] đúng với c[i]; ứng viên = tập c
    sim = q @ c.T
    rank = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return {**{f"R@{k}": round(100 * float((rank <= k).mean()), 2) for k in (1, 5, 10)}, "MRR": round(float((1 / rank).mean()), 4)}


res = {"n_queries": 5000, "catalog": N}
res["A_5000_candidates"] = {"text_to_image": strict(txt[idx], img[idx]), "image_to_text": strict(img[idx], txt[idx])}
print("A", json.dumps(res["A_5000_candidates"]), flush=True)

flat_img, flat_txt = load_index("laion_xlmr_img_flat.index"), load_index("laion_xlmr_txt_flat.index")
hnsw_img, hnsw_txt = load_index("laion_xlmr_img_hnsw.index"), load_index("laion_xlmr_txt_hnsw.index")

# B1: text -> ảnh trên toàn danh mục, đáp án chính xác
_, I = flat_img.search(np.ascontiguousarray(txt[idx]), 10)
hit = (I == idx[:, None])
rank = np.where(hit.any(1), hit.argmax(1) + 1, 11)
res["B_full_catalog_text_to_image_exact"] = {
    **{f"R@{k}": round(100 * float((rank <= k).mean()), 2) for k in (1, 5, 10)},
    "MRR@10": round(float(np.where(rank <= 10, 1 / rank, 0).mean()), 4)}
print("B1", res["B_full_catalog_text_to_image_exact"], flush=True)


def relevance(index, queries, drop_self):
    k = 10 + int(drop_self)
    _, I = index.search(np.ascontiguousarray(queries), k)
    pl, pg = [], []
    for q_id, row in zip(idx, I):
        row = [j for j in row if not (drop_self and j == q_id)][:10]
        pl.append(np.mean(leaf[row] == leaf[q_id])); pg.append(np.mean(grp[row] == grp[q_id]))
    return {"P@10_cung_category_la": round(100 * float(np.mean(pl)), 2), "P@10_cung_nhom_cap2": round(100 * float(np.mean(pg)), 2)}


res["B_relevance"] = {
    "text_to_image": relevance(flat_img, txt[idx], False),
    "image_to_image_loai_chinh_no": relevance(flat_img, img[idx], True),
    "image_to_text": relevance(flat_txt, img[idx], False),
}
for k, v in res["B_relevance"].items():
    print("B2", k, v, flush=True)

# C: độ trễ HNSW một truy vấn
q = np.ascontiguousarray(txt[idx[:500]])
for name, ix in (("hnsw_img", hnsw_img), ("hnsw_txt", hnsw_txt), ("flat_img", flat_img)):
    t = time.perf_counter()
    for i in range(500):
        ix.search(q[i:i + 1], 10)
    res.setdefault("C_latency_ms", {})[name] = round((time.perf_counter() - t) / 500 * 1000, 3)
_, Ih = hnsw_img.search(np.ascontiguousarray(txt[idx]), 10)
res["C_hnsw_vs_flat_text_to_image_top10_overlap_pct"] = round(100 * float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(I, Ih)])), 2)
print("C", res["C_latency_ms"], res["C_hnsw_vs_flat_text_to_image_top10_overlap_pct"], flush=True)

json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("Đã lưu", OUT)
