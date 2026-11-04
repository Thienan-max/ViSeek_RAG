# -*- coding: utf-8 -*-
"""Giai đoạn 2: sàng lọc encoder cho truy vấn tiếng Việt trên dữ liệu Tiki (chạy được trên CPU).

Tác vụ: text (tên sản phẩm tiếng Việt) -> ảnh, và ảnh -> text, trong N ứng viên, mỗi truy vấn
đúng 1 đáp án (ảnh trùng byte đã bị loại ở bước validate_dataset).

    python scripts/eval_screening.py --models openai fashionklip stmulti laion_xlmr \
        --fk_ckpt path/to/pai-clip-commercial-base-en.pt --n 2000

Model:
  openai      CLIP ViT-B/32 (quickgelu) gốc, tiếng Anh        -> baseline
  fashionklip checkpoint FashionKLIP-Base (quickgelu), tiếng Anh
  stmulti     text: sentence-transformers/clip-ViT-B-32-multilingual-v1; ảnh: CLIP ViT-B/32 gốc
  laion_xlmr  open_clip 'xlm-roberta-base-ViT-B-32' / 'laion5b_s13b_b90k' (LAION-5B, text encoder XLM-R)
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
import open_clip
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--fk_ckpt")
ap.add_argument("--meta", default=os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"))
ap.add_argument("--images", default=os.path.join(ROOT, "data", "images"))
ap.add_argument("--cache", default=os.path.join(ROOT, "data", "cache"))
ap.add_argument("--out", default=os.path.join(ROOT, "reports", "phase2_screening.json"))
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
os.makedirs(args.cache, exist_ok=True)

rows = [json.loads(l) for l in open(args.meta, encoding="utf-8") if l.strip()]
idx = np.random.RandomState(42).choice(len(rows), args.n, replace=False)
sub = [rows[i] for i in idx]
texts = [r["name"] for r in sub]
paths = [os.path.join(args.images, r["image_file"]) for r in sub]
print(f"N={args.n} | ví dụ truy vấn: {texts[0][:70]}", flush=True)


@torch.inference_mode()
def encode_open_clip(model, preprocess, tokenizer):
    pix = torch.stack([preprocess(Image.open(p).convert("RGB")).half() for p in paths])
    ie, te = [], []
    for i in range(0, args.n, 100):
        ie.append(F.normalize(model.encode_image(pix[i:i + 100].float()), dim=-1))
        te.append(F.normalize(model.encode_text(tokenizer(texts[i:i + 100])), dim=-1))
    return torch.cat(ie).numpy(), torch.cat(te).numpy()


def text_latency_ms(fn, n=30):
    qs = texts[:n]
    fn(qs[0])  # khởi động
    t = time.perf_counter()
    for q in qs:
        fn(q)
    return (time.perf_counter() - t) / n * 1000


def metrics(q, c):
    sim = q @ c.T
    rank = (sim > np.diag(sim)[:, None]).sum(1) + 1
    r = {f"R@{k}": round(100 * float((rank <= k).mean()), 2) for k in (1, 5, 10)}
    r["MRR"] = round(float((1 / rank).mean()), 4)
    return r


def build(name):
    """Trả về (img_emb, txt_emb, hàm encode 1 query text -> để đo độ trễ)."""
    if name in ("openai", "stmulti"):
        m, _, pp = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        m.eval(); tok = open_clip.get_tokenizer("ViT-B-32")
        ie, te = encode_open_clip(m, pp, tok)
        if name == "openai":
            return ie, te, lambda q: m.encode_text(tok([q]))
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device="cpu")
        te = st.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        return ie, te.astype(np.float32), lambda q: st.encode([q])  # ảnh dùng encoder CLIP gốc
    if name == "fashionklip":
        sd = torch.load(args.fk_ckpt, map_location="cpu", weights_only=True)["state_dict"]
        m, _, pp = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained=None)
        m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
        m.eval(); tok = open_clip.get_tokenizer("ViT-B-32")
        ie, te = encode_open_clip(m, pp, tok)
        return ie, te, lambda q: m.encode_text(tok([q]))
    if name == "laion_xlmr":
        # repo HF không có open_clip_config.json (hf-hub trả 404) nên dùng tên có sẵn trong open_clip
        m, _, pp = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
        m.eval(); tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
        ie, te = encode_open_clip(m, pp, tok)
        return ie, te, lambda q: m.encode_text(tok([q]))
    raise SystemExit(f"model không biết: {name}")


results = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
for name in args.models:
    t0 = time.time()
    ie, te, enc1 = build(name)
    with torch.inference_mode():
        lat = text_latency_ms(enc1)
    np.save(os.path.join(args.cache, f"{name}_img_n{args.n}.npy"), ie)
    np.save(os.path.join(args.cache, f"{name}_txt_n{args.n}.npy"), te)
    results[f"{name}|n={args.n}"] = {
        "text_to_image": metrics(te, ie), "image_to_text": metrics(ie, te),
        "text_encode_ms_cpu": round(lat, 1), "seconds": round(time.time() - t0)}
    print(name, json.dumps(results[f"{name}|n={args.n}"], ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("Đã lưu", args.out)
