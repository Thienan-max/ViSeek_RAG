# -*- coding: utf-8 -*-
"""Giai đoạn 3: tính embedding (ảnh + tên) bằng LAION XLM-R rồi dựng FAISS. Có checkpoint theo lô.

    python scripts/build_index.py              # chạy toàn bộ, ngắt rồi chạy lại sẽ tiếp tục
    python scripts/build_index.py --limit 256  # chạy thử nhỏ

Ra:
  data/embeddings/<model>/{img,txt}_XXXX.npy   checkpoint theo lô
  vector_store/<model>_{img,txt}_{flat,hnsw}.index
  vector_store/id_mapping.json                 {vector_id: id sản phẩm Tiki}
"""
import argparse, json, os, sys, time

import faiss, numpy as np, open_clip, torch, torch.nn.functional as F
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--meta", default=os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"))
ap.add_argument("--images", default=os.path.join(ROOT, "data", "images"))
ap.add_argument("--emb_dir", default=os.path.join(ROOT, "data", "embeddings", "laion_xlmr"))
ap.add_argument("--store", default=os.path.join(ROOT, "vector_store"))
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--threads", type=int, default=0, help="0 = số luồng logic")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
torch.set_num_threads(args.threads or os.cpu_count())
MODEL = "laion_xlmr"

rows = [json.loads(l) for l in open(args.meta, encoding="utf-8") if l.strip()]
if args.limit:
    rows = rows[:args.limit]
N = len(rows)
os.makedirs(args.emb_dir, exist_ok=True)
os.makedirs(args.store, exist_ok=True)

model, _, preprocess = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
model.eval()
tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
PAD = tok.tokenizer.pad_token_id


def load_batch(items):
    return torch.stack([preprocess(Image.open(os.path.join(args.images, r["image_file"])).convert("RGB")) for r in items])


@torch.inference_mode()
def embed_images(items):
    # Dùng luồng thay vì DataLoader nhiều tiến trình (spawn trên Windows chạy lại cả script).
    # Tiền xử lý lô kế tiếp trong lúc model đang encode lô hiện tại.
    from concurrent.futures import ThreadPoolExecutor
    batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    out = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        nxt = ex.submit(load_batch, batches[0])
        for k in range(len(batches)):
            x = nxt.result()
            if k + 1 < len(batches):
                nxt = ex.submit(load_batch, batches[k + 1])
            out.append(F.normalize(model.encode_image(x), dim=-1))
    return torch.cat(out).numpy().astype(np.float32)


@torch.inference_mode()
def embed_texts(items):
    ids = tok([r["name"] for r in items])
    order = np.argsort((ids != PAD).sum(1).numpy())  # sắp theo độ dài để cắt đệm hiệu quả
    out = np.zeros((len(items), 512), dtype=np.float32)
    for i in range(0, len(items), args.batch):
        sel = order[i:i + args.batch]
        b = ids[sel]
        b = b[:, : int((b != PAD).sum(1).max())]  # bỏ phần đệm; kết quả giống bản đệm đủ (cos >= 0.9999997)
        out[sel] = F.normalize(model.encode_text(b), dim=-1).numpy()
    return out


n_chunks = (N + args.chunk - 1) // args.chunk
t0 = time.time()
for c in range(n_chunks):
    lo, hi = c * args.chunk, min(N, (c + 1) * args.chunk)
    fi, ft = (os.path.join(args.emb_dir, f"{k}_{c:04d}.npy") for k in ("img", "txt"))
    if os.path.exists(fi) and os.path.exists(ft):
        continue  # đã xong ở lần chạy trước
    items = rows[lo:hi]
    t = time.time()
    ie, te = embed_images(items), embed_texts(items)
    np.save(ft, te); np.save(fi, ie)  # ghi txt trước, img sau; cả hai tồn tại mới tính là xong lô
    done = hi
    el = time.time() - t0
    print(f"lô {c + 1}/{n_chunks} ({hi:,}/{N:,}) {time.time() - t:.0f}s | đã chạy {el / 60:.1f} phút", flush=True)

# ---- gộp + dựng FAISS ----
img = np.concatenate([np.load(os.path.join(args.emb_dir, f"img_{c:04d}.npy")) for c in range(n_chunks)])
txt = np.concatenate([np.load(os.path.join(args.emb_dir, f"txt_{c:04d}.npy")) for c in range(n_chunks)])
assert img.shape == txt.shape == (N, 512), (img.shape, txt.shape, N)
assert np.isfinite(img).all() and np.isfinite(txt).all()
print("norm ảnh min/max:", float(np.linalg.norm(img, axis=1).min()), float(np.linalg.norm(img, axis=1).max()), flush=True)
np.save(os.path.join(args.emb_dir, "img_all.npy"), img)
np.save(os.path.join(args.emb_dir, "txt_all.npy"), txt)


def save_index(index, path):  # tránh lỗi đường dẫn Unicode của faiss.write_index trên Windows
    with open(path, "wb") as f:
        f.write(faiss.serialize_index(index).tobytes())


for kind, mat in (("img", img), ("txt", txt)):
    flat = faiss.IndexFlatIP(512); flat.add(mat)
    hnsw = faiss.IndexHNSWFlat(512, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 100
    t = time.time(); hnsw.add(mat); hnsw.hnsw.efSearch = 64
    print(f"HNSW {kind}: dựng {time.time() - t:.1f}s", flush=True)
    save_index(flat, os.path.join(args.store, f"{MODEL}_{kind}_flat.index"))
    save_index(hnsw, os.path.join(args.store, f"{MODEL}_{kind}_hnsw.index"))
    # kiểm tra: HNSW so với tìm chính xác, trên 500 truy vấn
    q = mat[np.random.RandomState(0).choice(N, min(500, N), replace=False)]
    _, gt = flat.search(q, 10); _, ap_ = hnsw.search(q, 10)
    overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(gt, ap_)])
    t = time.perf_counter(); [hnsw.search(q[i:i + 1], 10) for i in range(len(q))]
    lat = (time.perf_counter() - t) / len(q) * 1000
    t = time.perf_counter(); [flat.search(q[i:i + 1], 10) for i in range(len(q))]
    lat_flat = (time.perf_counter() - t) / len(q) * 1000
    print(f"[{kind}] ntotal={hnsw.ntotal:,} | HNSW trùng top-10 với Flat: {100 * overlap:.1f}% | "
          f"độ trễ HNSW {lat:.2f} ms, Flat {lat_flat:.2f} ms", flush=True)

with open(os.path.join(args.store, "id_mapping.json"), "w", encoding="utf-8") as f:
    json.dump({i: r["id"] for i, r in enumerate(rows)}, f)
print(f"XONG sau {(time.time() - t0) / 60:.1f} phút. Chỉ mục ở {args.store}", flush=True)
