# -*- coding: utf-8 -*-
"""Phân tích bổ sung cho eval_screening.py (dùng embedding đã cache, không tính lại ảnh).

1) Ảnh hưởng của việc cắt 77 token: chia truy vấn thành nhóm bị cắt / không bị cắt.
2) Kiểm tra "nhớ thuộc lòng": thay tên sản phẩm bằng tên NGÀNH HÀNG ngắn (truy vấn mà
   không model nào có thể đã thấy nguyên cặp ảnh-tên khi huấn luyện) và đo R-precision.

    python scripts/analyze_screening.py --n 2000 --fk_ckpt <pai-clip ...pt>
"""
import argparse, json, os, sys
from collections import defaultdict

import numpy as np, torch, torch.nn.functional as F
import open_clip

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--fk_ckpt", required=True)
ap.add_argument("--min_cat", type=int, default=4, help="ngành hàng phải có >= số sản phẩm này trong mẫu")
ap.add_argument("--meta", default=os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"))
ap.add_argument("--cache", default=os.path.join(ROOT, "data", "cache"))
ap.add_argument("--out", default=os.path.join(ROOT, "reports", "phase2_analysis.json"))
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())

rows = [json.loads(l) for l in open(args.meta, encoding="utf-8") if l.strip()]
idx = np.random.RandomState(42).choice(len(rows), args.n, replace=False)  # cùng mẫu với eval_screening
sub = [rows[i] for i in idx]
texts = [r["name"] for r in sub]
cats = [r["primary_category_name"] for r in sub]

# ---------- tokenizer + encoder văn bản cho từng model ----------
def make_text_encoder(name):
    if name in ("openai", "fashionklip"):
        m, _, _ = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai" if name == "openai" else None)
        if name == "fashionklip":
            sd = torch.load(args.fk_ckpt, map_location="cpu", weights_only=True)["state_dict"]
            m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        tok = open_clip.get_tokenizer("ViT-B-32")
        n_tok = lambda ts: [len(open_clip.tokenizer._tokenizer.encode(t)) + 2 for t in ts]
        limit = 77
        enc = lambda ts: F.normalize(m.eval().encode_text(tok(ts)), dim=-1).detach().numpy()
    elif name == "laion_xlmr":
        m, _, _ = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
        tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
        hf = tok.tokenizer
        n_tok = lambda ts: [len(x) for x in hf(ts, add_special_tokens=True)["input_ids"]]
        limit = 77
        enc = lambda ts: F.normalize(m.eval().encode_text(tok(ts)), dim=-1).detach().numpy()
    elif name == "stmulti":
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device="cpu")
        limit = st.max_seq_length
        n_tok = lambda ts: [len(x) for x in st.tokenizer(ts, add_special_tokens=True)["input_ids"]]
        enc = lambda ts: st.encode(ts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    return enc, n_tok, limit


def ranks_t2i(te, ie):
    sim = te @ ie.T
    return (sim > np.diag(sim)[:, None]).sum(1) + 1


cat_count = defaultdict(list)
for i, c in enumerate(cats):
    cat_count[c].append(i)
eligible = {c: v for c, v in cat_count.items() if len(v) >= args.min_cat}
print(f"ngành hàng đủ điều kiện (>= {args.min_cat} sp trong mẫu): {len(eligible)} | "
      f"số sản phẩm thuộc chúng: {sum(len(v) for v in eligible.values())}", flush=True)

report = {"n": args.n, "eligible_categories": len(eligible)}
for name in ("openai", "fashionklip", "stmulti", "laion_xlmr"):
    ie = np.load(os.path.join(args.cache, f"{name}_img_n{args.n}.npy"))
    te = np.load(os.path.join(args.cache, f"{name}_txt_n{args.n}.npy"))
    enc, n_tok, limit = make_text_encoder(name)

    # 1) cắt token
    lens = np.array(n_tok(texts))
    cut = lens > limit
    rk = ranks_t2i(te, ie)
    part = lambda mask: {"n": int(mask.sum()), "R@1": round(100 * float((rk[mask] <= 1).mean()), 2),
                         "R@10": round(100 * float((rk[mask] <= 10).mean()), 2)} if mask.any() else None
    # 2) truy vấn bằng tên ngành hàng
    names = list(eligible)
    qe = enc(names)
    sim = qe @ ie.T
    rp = []
    for qi, c in enumerate(names):
        members = set(eligible[c]); k = len(members)
        top = np.argsort(-sim[qi])[:k]
        rp.append(len(members & set(top.tolist())) / k)
    report[name] = {
        "token_limit": int(limit), "pct_truncated": round(100 * float(cut.mean()), 1),
        "median_tokens": int(np.median(lens)),
        "t2i_not_truncated": part(~cut), "t2i_truncated": part(cut),
        "category_query_Rprecision": round(100 * float(np.mean(rp)), 2),
    }
    print(name, json.dumps(report[name], ensure_ascii=False), flush=True)

json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("Đã lưu", args.out)
