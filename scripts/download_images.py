# -*- coding: utf-8 -*-
"""Tải ảnh Tiki cho data/processed/tiki_clean.jsonl (có resume, giới hạn tốc độ, kiểm tra ảnh).

Kế thừa khung của Do an refactor/scripts/download_and_clean.py (session theo luồng, Retry,
resume), cải tiến:
  - mặc định 8 luồng (lần 1: 32) và tự lùi khi gặp 429, tôn trọng Retry-After
  - kiểm tra Content-Type và giải mã bằng PIL (lần 1 chỉ kiểm tra > 1024 byte, có thể
    lưu nhầm trang HTML lỗi)
  - PNG/RGBA được ghép lên nền trắng rồi lưu JPEG, nên mọi file đều đúng đuôi .jpg
  - ghi nhật ký lỗi (data/processed/download_failed.jsonl) thay vì bỏ qua im lặng
  - --limit để chạy thử vài ảnh trước khi chạy toàn bộ

    python scripts/download_images.py --limit 20     # chạy thử
    python scripts/download_images.py                # chạy toàn bộ (có thể ngắt và chạy tiếp)
"""
import argparse, io, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from PIL import Image, PngImagePlugin
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PngImagePlugin.MAX_TEXT_CHUNK = 64 * 1024 * 1024  # một số PNG có metadata text lớn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--input", default=os.path.join(ROOT, "data", "processed", "tiki_clean.jsonl"))
ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "images"))
ap.add_argument("--failed", default=os.path.join(ROOT, "data", "processed", "download_failed.jsonl"))
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="chỉ tải N ảnh đầu (0 = tất cả)")
ap.add_argument("--min_bytes", type=int, default=1024)
args = ap.parse_args()

tl = threading.local()


def session():
    if not hasattr(tl, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0 Safari/537.36",
                          "Accept": "image/*"})
        retry = Retry(total=4, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504],
                      respect_retry_after_header=True, allowed_methods=["GET"])
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=args.workers, pool_maxsize=args.workers))
        tl.s = s
    return tl.s


def to_rgb(img):
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def fetch(row):
    path = os.path.join(args.outdir, row["image_file"])
    if os.path.exists(path) and os.path.getsize(path) >= args.min_bytes:
        return row["id"], "skipped", None
    try:
        r = session().get(row["thumbnail_url"], timeout=15)
        if r.status_code != 200:
            return row["id"], "failed", f"http_{r.status_code}"
        if not r.headers.get("content-type", "").startswith("image/"):
            return row["id"], "failed", f"content_type:{r.headers.get('content-type')}"
        if len(r.content) < args.min_bytes:
            return row["id"], "failed", f"too_small:{len(r.content)}"
        img = Image.open(io.BytesIO(r.content))
        img.load()  # giải mã thật sự, bắt ảnh hỏng
        tmp = path + ".part"
        to_rgb(img).save(tmp, "JPEG", quality=95)
        os.replace(tmp, path)  # ghi nguyên tử, tránh file dở dang khi bị ngắt
        return row["id"], "ok", None
    except Exception as e:
        return row["id"], "failed", f"{type(e).__name__}:{e}"[:200]


def main():
    os.makedirs(args.outdir, exist_ok=True)
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    for f in os.listdir(args.outdir):  # dọn file dở dang của lần chạy trước
        if f.endswith(".part"):
            os.remove(os.path.join(args.outdir, f))

    print(f"Tải {len(rows):,} ảnh vào {args.outdir} ({args.workers} luồng)", flush=True)
    stats, t0, done = {"ok": 0, "skipped": 0, "failed": 0}, time.time(), 0
    with open(args.failed, "a", encoding="utf-8") as fail_f, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, r): r for r in rows}
        for fut in as_completed(futs):
            pid, status, err = fut.result()
            stats[status] += 1
            done += 1
            if status == "failed":
                fail_f.write(json.dumps({"id": pid, "error": err}, ensure_ascii=False) + "\n")
                fail_f.flush()
            if done % 500 == 0 or done == len(rows):
                el = time.time() - t0
                print(f"  {done:,}/{len(rows):,} | {stats} | {done / max(el, 1e-9):.1f} ảnh/s", flush=True)
    print("Xong:", stats, f"| lỗi ghi ở {args.failed}" if stats["failed"] else "")


if __name__ == "__main__":
    main()
