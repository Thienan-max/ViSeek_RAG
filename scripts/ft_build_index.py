# -*- coding: utf-8 -*-
"""Fine-tune bước 6: dựng index chữ (FAISS Flat) cho model fine-tune, để app chọn được model.

    python -X utf8 scripts/ft_build_index.py --runs gallery_l4 kg_l4
Đọc data/finetune/runs/<run>/txt_orig.npy (ft_eval.py đã mã hoá 57k tên theo đúng thứ tự tiki_final.jsonl)
Ra: vector_store/laion_xlmr_txt_flat_<run>.index ; kiểm tra: encode_text của Recommender khớp vector đã lưu.
"""
import argparse, json, os, sys

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import FT_DIR, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=["gallery_l4", "kg_l4"])
args = ap.parse_args()
store = os.path.join(ROOT, "vector_store")

# thứ tự dòng: zero-shot đã lưu phải trùng index gốc -> cùng thứ tự với id_mapping
base = faiss.deserialize_index(np.frombuffer(open(os.path.join(store, "laion_xlmr_txt_flat.index"), "rb").read(), dtype=np.uint8))
zs = np.load(os.path.join(FT_DIR, "runs", "zero_shot", "txt_orig.npy"))
probe = np.random.RandomState(0).choice(len(zs), 200, replace=False)
cos = (np.stack([base.reconstruct(int(i)) for i in probe]) * zs[probe]).sum(1)
print(f"zero-shot đã lưu vs index gốc: cos min {cos.min():.6f}", flush=True)
assert cos.min() > 0.9999

for run in args.runs:
    x = np.ascontiguousarray(np.load(os.path.join(FT_DIR, "runs", run, "txt_orig.npy")), dtype=np.float32)
    assert x.shape == (base.ntotal, 512) and np.isfinite(x).all()
    ix = faiss.IndexFlatIP(512); ix.add(x)
    with open(os.path.join(store, f"laion_xlmr_txt_flat_{run}.index"), "wb") as f:  # write_index lỗi đường dẫn Unicode
        f.write(faiss.serialize_index(ix).tobytes())
    print(f"{run}: {ix.ntotal:,} vector", flush=True)

# kiểm tra đường mã hoá của app (Recommender.encode_text) khớp vector lúc đánh giá
from recommender import Recommender, TEXT_MODELS
rec = Recommender()
rows = rec.rows
for m in rec.text_models:
    run = TEXT_MODELS[m]["run"] or "zero_shot"
    saved = np.load(os.path.join(FT_DIR, "runs", run, "txt_orig.npy"))
    c = [float(rec.encode_text(rows[i]["name"], m) @ saved[i]) for i in probe[:30]]
    print(f"[{m}] encode_text vs vector đã lưu: cos min {min(c):.6f}", flush=True)
    assert min(c) > 0.9999
print(json.dumps({"models": rec.text_models, "default": rec.default_model}))
