# -*- coding: utf-8 -*-
"""Fine-tune bước 2: tính trước hidden state đầu vào layer START cho mọi tên sản phẩm (2 bản: có dấu, bỏ dấu).

    python -X utf8 scripts/ft_cache.py --start 8
Ra: data/finetune/cache_L{start}_{orig,noacc}_{h,off}.npy  và zs_{orig,noacc}.npy (vector zero-shot để đối chiếu)
"""
import argparse, os, sys, time

import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents
from ft_common import FT_DIR, PAD, load_model, load_rows, run_top, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=int, default=8)
ap.add_argument("--batch", type=int, default=128)
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
os.makedirs(FT_DIR, exist_ok=True)

rows = load_rows(); N = len(rows)
model, _, tok = load_model()
ids_cache = {}

for variant in ("orig", "noacc"):
    texts = [r["name"] if variant == "orig" else strip_accents(r["name"]) for r in rows]
    ids = tok(texts); lens = (ids != PAD).sum(1).numpy()
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    H = np.lib.format.open_memmap(os.path.join(FT_DIR, f"cache_L{args.start}_{variant}_h.npy"), mode="w+",
                                  dtype=np.float16, shape=(int(off[-1]), 768))
    zs = np.zeros((N, 512), dtype=np.float32)
    order = np.argsort(lens); t0 = time.time()
    with torch.inference_mode():
        for k in range(0, N, args.batch):
            sel = order[k:k + args.batch]
            b = ids[sel][:, : int(lens[sel].max())]; am = (b != PAD).long()
            out = model.text.transformer(input_ids=b, attention_mask=am, output_hidden_states=True)
            h = out.hidden_states[args.start]
            zs[sel] = run_top(model, h, am, args.start).numpy()
            hh = h.half().numpy()
            for j, i in enumerate(sel):
                H[off[i]:off[i + 1]] = hh[j, : lens[i]]
    H.flush(); del H
    np.save(os.path.join(FT_DIR, f"cache_L{args.start}_{variant}_off.npy"), off)
    np.save(os.path.join(FT_DIR, f"zs_{variant}.npy"), zs)
    print(f"{variant}: {off[-1]:,} token, {(time.time() - t0) / 60:.1f} phút", flush=True)

# đối chiếu với embedding chữ đã dùng để dựng index
ref = np.load(os.path.join(os.path.dirname(FT_DIR), "embeddings", "laion_xlmr", "txt_all.npy"))
zs = np.load(os.path.join(FT_DIR, "zs_orig.npy"))
print("cos với txt_all.npy: min", float((ref * zs).sum(1).min()), "mean", float((ref * zs).sum(1).mean()))
