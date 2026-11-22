# -*- coding: utf-8 -*-
"""v4 bước 1: mã hoá ảnh + tên sản phẩm bằng nhiều encoder (zero-shot, KHÔNG train), để so sánh công bằng.

Chạy trên Kaggle (GPU) hoặc CPU để thử. Mọi encoder đọc CÙNG ảnh, CÙNG tên, CÙNG thứ tự tiki_final.jsonl.

    python v4_encode.py --data <thư mục có tiki_final.jsonl, images/, split.json> --out <thư mục ra> \
        --models laion clip siglip2 visiglip mt clip_en [--limit 256]

Model:
  laion    : open_clip xlm-roberta-base-ViT-B-32 / laion5b_s13b_b90k   (encoder của v3)
  clip     : open_clip ViT-B-32-quickgelu / openai                      (CLIP gốc, chỉ tiếng Anh)
  siglip2  : open_clip ViT-B-16-SigLIP2-256 / webli                     (đa ngôn ngữ, 2025)
  visiglip : HF minhnguyent546/ViSigLIP-OT (trust_remote_code)          (chuyên tiếng Việt, 2026)
  mt       : dịch tên val+test sang tiếng Anh bằng vinai/vinai-translate-vi2en-v2 -> translations.json
  clip_en  : CLIP gốc mã hoá tên ĐÃ DỊCH (translate-test), cần chạy mt trước

Ra (mỗi model một thư mục <out>/<model>/):
  img.npy [N,d], txt_orig.npy [N,d], txt_noacc.npy [N,d]   (float32, đã chuẩn hoá L2)
  meta.json: tên model, số tham số, thời gian, phiên bản thư viện, kiểm tra nhanh
  clip_en: txt_en.npy [M,d] + idx.npy [M] (chỉ số sản phẩm tương ứng)
Đã có file thì bỏ qua (chạy lại sau khi Kaggle ngắt sẽ làm tiếp).
"""
import argparse, json, os, platform, sys, time, unicodedata

import numpy as np, torch, torch.nn.functional as F
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OPEN_CLIP = {
    "laion": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"),
    "clip": ("ViT-B-32-quickgelu", "openai"),
    "siglip2": ("ViT-B-16-SigLIP2-256", "webli"),
}
HF_VISIGLIP = "minhnguyent546/ViSigLIP-OT"
HF_MT = "vinai/vinai-translate-vi2en-v2"


def strip_accents(s):  # giống hệt scripts/bm25.py (dùng cho biến thể bỏ dấu của v3)
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class JpegStore:
    """Toàn bộ ảnh JPEG (chưa giải nén) nằm trong RAM: một mảng uint8 liền khối + mảng vị trí.

    /kaggle/input là ổ mạng: đọc lẻ 57k file nhỏ chậm vì độ trễ từng file, và mỗi encoder lại đọc lại từ đầu.
    Đọc một lần bằng nhiều luồng rồi dùng chung cho mọi encoder. Giữ dạng nén (~1,5 GB) thay vì giải nén sẵn
    (~13 GB); giải nén ảnh 280 px chỉ ~1 ms. Một mảng numpy (không phải list bytes) để worker của DataLoader
    dùng chung bộ nhớ khi fork, không bị nhân bản do đếm tham chiếu.
    """

    def __init__(self, root, files, threads=32):
        from concurrent.futures import ThreadPoolExecutor

        def read(f):
            with open(os.path.join(root, f), "rb") as fh:
                return fh.read()

        t = time.time()
        with ThreadPoolExecutor(threads) as ex:
            datas = list(ex.map(read, files, chunksize=64))
        self.off = np.cumsum([0] + [len(d) for d in datas]).astype(np.int64)
        self.buf = np.frombuffer(b"".join(datas), dtype=np.uint8)
        del datas
        self.read_s = round(time.time() - t, 1)
        log(f"nạp {len(files):,} ảnh vào RAM: {self.buf.nbytes / 2**20:.0f} MB trong {self.read_s}s ({threads} luồng)")

    def __len__(self):
        return len(self.off) - 1

    def open(self, i):
        import io
        return Image.open(io.BytesIO(self.buf[self.off[i]:self.off[i + 1]].tobytes()))


class Images(torch.utils.data.Dataset):
    def __init__(self, store, tf):
        self.store, self.tf = store, tf

    def __len__(self):
        return len(self.store)

    def __getitem__(self, i):
        im = self.store.open(i).convert("RGB")
        return self.tf(im) if self.tf else im


def collate(batch):
    return torch.stack(batch) if isinstance(batch[0], torch.Tensor) else batch


def versions():
    import importlib.metadata as md
    out = {"python": platform.python_version(), "torch": torch.__version__}
    for p in ("open_clip_torch", "transformers", "timm"):
        try:
            out[p] = md.version(p)
        except Exception:
            out[p] = None
    out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu"
    return out


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# ---------------------------------------------------------------- encoder
class OpenClipEnc:
    def __init__(self, key, dev):
        import open_clip
        name, pre = OPEN_CLIP[key]
        self.model, _, self.tf = open_clip.create_model_and_transforms(name, pretrained=pre, device=dev)
        self.model.eval(); self.tok = open_clip.get_tokenizer(name); self.dev = dev
        self.info = {"lib": "open_clip", "name": name, "pretrained": pre, "params_total": n_params(self.model),
                     "params_image": n_params(self.model.visual)}
        self.info["params_text"] = self.info["params_total"] - self.info["params_image"]

    @torch.inference_mode()
    def images(self, batch):
        return F.normalize(self.model.encode_image(batch.to(self.dev)).float(), dim=-1).cpu()

    @torch.inference_mode()
    def texts(self, texts):
        return F.normalize(self.model.encode_text(self.tok(texts).to(self.dev)).float(), dim=-1).cpu()


class ViSigLIPEnc:
    def __init__(self, dev):
        from huggingface_hub import model_info
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(HF_VISIGLIP, trust_remote_code=True).to(dev).eval()
        self.tf, self.dev = None, dev  # ảnh truyền dạng PIL, model tự tiền xử lý (resize 256, crop 224)
        try:
            sha = model_info(HF_VISIGLIP).sha
        except Exception:
            sha = None
        self.info = {"lib": "transformers", "name": HF_VISIGLIP, "revision": sha, "params_total": n_params(self.model)}

    @torch.inference_mode()
    def images(self, pils):
        e = self.model.encode_image(pils, batch_size=len(pils), convert_to_tensor=True, normalize=True)
        return F.normalize(e.float(), dim=-1).cpu()

    @torch.inference_mode()
    def texts(self, texts):
        e = self.model.encode_text(texts, batch_size=len(texts), convert_to_tensor=True, normalize=True,
                                   padding=True, truncation=True, max_length=256)
        return F.normalize(e.float(), dim=-1).cpu()


def make_encoder(key, dev):
    return ViSigLIPEnc(dev) if key == "visiglip" else OpenClipEnc(key, dev)


# ---------------------------------------------------------------- các bước
def encode_texts(enc, texts, bs):
    out = []
    order = np.argsort([len(t) for t in texts])  # gom câu cùng độ dài để ít đệm; kết quả trả về đúng thứ tự gốc
    for s in range(0, len(texts), bs):
        out.append(enc.texts([texts[i] for i in order[s:s + bs]]))
    emb = torch.cat(out).numpy()
    res = np.empty_like(emb); res[order] = emb
    return res


def encode_images(enc, store, bs, workers):
    dl = torch.utils.data.DataLoader(Images(store, enc.tf), batch_size=bs, num_workers=workers,
                                     collate_fn=collate, pin_memory=torch.cuda.is_available())
    out, t0 = [], time.time()
    for k, b in enumerate(dl):
        out.append(enc.images(b))
        if k % 50 == 0:
            log(f"  ảnh {min((k + 1) * bs, len(store)):,}/{len(store):,} ({time.time() - t0:.0f}s)")
    return torch.cat(out).numpy()


def quick_check(img, txt):
    """R@1 tên->ảnh trong chính tập đang mã hoá (tối đa 2.000 dòng đầu) + độ lệch chuẩn hoá, để bắt lỗi sớm."""
    n = min(len(img), 2000)
    sc = torch.from_numpy(txt[:n]) @ torch.from_numpy(img[:n]).T
    r1 = float((sc.argmax(1) == torch.arange(n)).float().mean() * 100)
    pos = float(sc.diag().mean()); neg = float((sc.sum() - sc.diag().sum()) / (n * n - n))
    norms = np.linalg.norm(img, axis=1)
    return {"n": n, "R@1_in_subset": round(r1, 2), "cos_pos": round(pos, 4), "cos_neg": round(neg, 4),
            "norm_min": float(norms.min()), "norm_max": float(norms.max()),
            "finite": bool(np.isfinite(img).all() and np.isfinite(txt).all())}


def run_encoder(key, rows, args, dev, get_store):
    od = os.path.join(args.out, key); os.makedirs(od, exist_ok=True)
    files = {k: os.path.join(od, f"{k}.npy") for k in ("img", "txt_orig", "txt_noacc")}
    if all(os.path.exists(f) for f in files.values()) and os.path.exists(os.path.join(od, "meta.json")):
        log(f"[{key}] đã có, bỏ qua"); return
    log(f"[{key}] nạp model")
    t = time.time(); enc = make_encoder(key, dev); meta = {"model": key, **enc.info, "load_s": round(time.time() - t, 1)}
    names = [r["name"] for r in rows]
    t = time.time()
    txt = {"orig": encode_texts(enc, names, args.text_batch),
           "noacc": encode_texts(enc, [strip_accents(x) for x in names], args.text_batch)}
    meta["text_s"] = round(time.time() - t, 1)
    np.save(files["txt_orig"], txt["orig"]); np.save(files["txt_noacc"], txt["noacc"])
    log(f"[{key}] mã hoá 2×{len(names):,} tên: {meta['text_s']}s, d={txt['orig'].shape[1]}")
    t = time.time()
    img = encode_images(enc, get_store(), args.batch, args.workers)
    meta["image_s"] = round(time.time() - t, 1); meta["image_per_s"] = round(len(rows) / meta["image_s"], 1)
    np.save(files["img"], img)
    meta.update(n=len(rows), dim=int(img.shape[1]), preload_read_s=get_store().read_s, check_orig=quick_check(img, txt["orig"]),
                check_noacc=quick_check(img, txt["noacc"]), versions=versions())
    if torch.cuda.is_available():
        meta["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    json.dump(meta, open(os.path.join(od, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"[{key}] xong: ảnh {meta['image_s']}s ({meta['image_per_s']}/s) | kiểm tra {meta['check_orig']}")
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def eval_indices(rows, args):
    split = json.load(open(os.path.join(args.data, "split.json")))
    idx = sorted(split["val"] + split["test"])
    return [i for i in idx if i < len(rows)]


def run_mt(rows, args, dev):
    od = os.path.join(args.out, "mt"); os.makedirs(od, exist_ok=True)
    path = os.path.join(od, "translations.json")
    done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    idx = [i for i in eval_indices(rows, args) if str(i) not in done]
    if not idx:
        log("[mt] đã dịch đủ, bỏ qua"); return
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_MT, src_lang="vi_VN")
    model = AutoModelForSeq2SeqLM.from_pretrained(HF_MT).to(dev).eval()
    en_id = tok.convert_tokens_to_ids("en_XX")
    log(f"[mt] dịch {len(idx):,} tên (val+test)")
    idx = sorted(idx, key=lambda i: len(rows[i]["name"]))
    t0 = time.time()
    for s in range(0, len(idx), args.mt_batch):
        b = idx[s:s + args.mt_batch]
        enc = tok([rows[i]["name"] for i in b], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        with torch.inference_mode():
            out = model.generate(**enc, decoder_start_token_id=en_id, num_beams=5, early_stopping=True, max_new_tokens=128)
        for i, en in zip(b, tok.batch_decode(out, skip_special_tokens=True)):
            done[str(i)] = en
        if (s // args.mt_batch) % 20 == 0:
            log(f"  {min(s + args.mt_batch, len(idx)):,}/{len(idx):,} ({time.time() - t0:.0f}s) ví dụ: {rows[b[0]]['name']!r} -> {done[str(b[0])]!r}")
            json.dump(done, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(done, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"model": HF_MT, "n": len(done), "seconds": round(time.time() - t0, 1), "num_beams": 5, "versions": versions()},
              open(os.path.join(od, "meta.json"), "w", encoding="utf-8"), indent=1)
    log(f"[mt] xong {len(done):,} câu, {time.time() - t0:.0f}s")


def run_clip_en(rows, args, dev):
    od = os.path.join(args.out, "clip_en"); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, "txt_en.npy")):
        log("[clip_en] đã có, bỏ qua"); return
    tr = json.load(open(os.path.join(args.out, "mt", "translations.json"), encoding="utf-8"))
    idx = np.array(sorted(int(k) for k in tr))
    enc = OpenClipEnc("clip", dev)
    t = time.time(); emb = encode_texts(enc, [tr[str(i)] for i in idx], args.text_batch)
    np.save(os.path.join(od, "txt_en.npy"), emb); np.save(os.path.join(od, "idx.npy"), idx)
    json.dump({"model": "clip_en", **enc.info, "n": int(len(idx)), "text_s": round(time.time() - t, 1), "versions": versions()},
              open(os.path.join(od, "meta.json"), "w", encoding="utf-8"), indent=1)
    log(f"[clip_en] mã hoá {len(idx):,} tên đã dịch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["laion", "clip", "siglip2", "visiglip", "mt", "clip_en"])
    ap.add_argument("--limit", type=int, default=0, help="chỉ lấy N sản phẩm đầu (chạy thử)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--text_batch", type=int, default=256)
    ap.add_argument("--mt_batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--read_threads", type=int, default=32, help="số luồng đọc ảnh vào RAM")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [json.loads(l) for l in open(os.path.join(args.data, "tiki_final.jsonl"), encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    log(f"{len(rows):,} sản phẩm | thiết bị {dev} | {versions()}")
    store = []  # nạp ảnh vào RAM lần đầu cần tới, rồi dùng chung cho mọi encoder

    def get_store():
        if not store:
            store.append(JpegStore(os.path.join(args.data, "images"), [r["image_file"] for r in rows], args.read_threads))
        return store[0]

    for m in args.models:
        if m == "mt":
            run_mt(rows, args, dev)
        elif m == "clip_en":
            run_clip_en(rows, args, dev)
        else:
            run_encoder(m, rows, args, dev, get_store)
    log("HẾT")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
    # Sau khi nạp model dịch, tiến trình in "HẾT" nhưng không thoát (luồng nền của thư viện giữ lại; đã tái hiện
    # 2/2 lần). Mọi file đã ghi và đóng ở trên, nên thoát cứng để ô notebook không treo.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
