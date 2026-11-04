# -*- coding: utf-8 -*-
"""Kiểm tra toàn vẹn ảnh <-> metadata và xuất tiki_final.jsonl.

Kế thừa ý tưởng của Do an refactor/scripts/sanity_check.py, nhưng:
  - KHÔNG xoá ảnh và KHÔNG ghi đè metadata tại chỗ (lần 1 làm cả hai); chỉ ghi file mới
  - KHÔNG xoá ký tự non-ASCII (hàm clean_text lần 1 sẽ phá tiếng Việt)
  - thêm phát hiện ảnh trống (placeholder) và ảnh trùng byte-for-byte (làm mơ hồ đáp án khi đánh giá)

    python scripts/validate_dataset.py
Kết quả: data/processed/tiki_final.jsonl, data/processed/validate_report.json
"""
import argparse, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageStat

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--input", default=os.path.join(ROOT, "data", "processed", "tiki_clean.jsonl"))
ap.add_argument("--images", default=os.path.join(ROOT, "data", "images"))
ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "processed"))
ap.add_argument("--min_side", type=int, default=100)
ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()


def check(row):
    path = os.path.join(args.images, row["image_file"])
    if not os.path.exists(path):
        return row, "missing", None
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = im.convert("RGB")
            if min(im.size) < args.min_side:
                return row, "too_small", None
            if max(ImageStat.Stat(im).stddev) < 2.0:
                return row, "blank", None
        with open(path, "rb") as f:
            return row, "ok", hashlib.md5(f.read()).hexdigest()
    except Exception:
        return row, "corrupt", None


def main():
    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(check, rows))

    reasons, seen, kept = {}, set(), []
    for row, status, digest in results:
        if status == "ok" and digest in seen:
            status = "duplicate_bytes"
        if status != "ok":
            reasons[status] = reasons.get(status, 0) + 1
            continue
        seen.add(digest)
        kept.append(row)

    listed = {r["image_file"] for r in rows}
    orphans = sorted(f for f in os.listdir(args.images) if f.endswith(".jpg") and f not in listed)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "tiki_final.jsonl"), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"input_rows": len(rows), "kept": len(kept), "dropped_by_reason": reasons,
              "orphan_images": len(orphans), "orphan_examples": orphans[:10]}
    with open(os.path.join(args.outdir, "validate_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
