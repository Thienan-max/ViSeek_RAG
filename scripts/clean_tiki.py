# -*- coding: utf-8 -*-
"""Làm sạch dữ liệu Tiki: loại trùng ảnh, trùng (tên, seller), tên quá ngắn.

Chạy từ thư mục gốc dự án:
    python scripts/clean_tiki.py
Kết quả: data/processed/tiki_clean.jsonl và data/processed/clean_report.json
(không sửa file gốc).
"""
import argparse, hashlib, html, json, os, re, unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--input", default=os.path.join(ROOT, "data", "tiki_products_60k.jsonl"))
ap.add_argument("--outdir", default=os.path.join(ROOT, "data", "processed"))
ap.add_argument("--min_name_len", type=int, default=10)
args = ap.parse_args()


_TAG = re.compile(r"<[^>]+>")
# ký tự điều khiển, zero-width, BOM và emoji/ký hiệu; KHÔNG đụng chữ có dấu tiếng Việt
_JUNK = re.compile("[\x00-\x08\x0b-\x1f\x7f​-‍⁠﻿"
                   "\U0001F000-\U0001FAFF☀-➿️]")


def norm_text(s):
    """Làm sạch text giữ nguyên tiếng Việt (khác clean_text lần 1 vốn xoá mọi ký tự non-ASCII)."""
    s = html.unescape(s or "")
    s = _TAG.sub(" ", s)
    s = _JUNK.sub(" ", unicodedata.normalize("NFC", s))
    return re.sub(r"\s+", " ", s).strip()


def image_key(url):
    m = re.search(r"/ts/product/(.+?)\.(?:jpe?g|png|webp)", url or "", re.I)
    if m:
        return m.group(1).lower()
    # URL dạng khác (vd /media/catalog/product/...): dùng hash để tên file luôn hợp lệ trên Windows
    return "u_" + hashlib.md5((url or "").encode("utf-8")).hexdigest()[:20]


rows, bad_json = [], 0
with open(args.input, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad_json += 1

drop = Counter()
seen_img, seen_ns, kept = set(), set(), []
for r in rows:
    r["name"] = norm_text(r.get("name"))
    r["brand_name"] = norm_text(r.get("brand_name")) or "No Brand"
    r["seller_name"] = norm_text(r.get("seller_name"))
    r["primary_category_name"] = norm_text(r.get("primary_category_name"))
    if not r.get("thumbnail_url"):
        drop["no_thumbnail"] += 1; continue
    if len(r["name"]) < args.min_name_len:
        drop["name_too_short"] += 1; continue
    if (r.get("price") or 0) <= 0:
        drop["price_invalid"] += 1; continue
    ik = image_key(r["thumbnail_url"])
    if ik in seen_img:
        drop["duplicate_image"] += 1; continue
    nk = (r["name"].lower(), r["seller_name"].lower())
    if nk in seen_ns:
        drop["duplicate_name_seller"] += 1; continue
    seen_img.add(ik); seen_ns.add(nk)
    r["image_file"] = ik.replace("/", "_") + ".jpg"  # tên file ảnh cục bộ cho bước tải ảnh
    kept.append(r)

os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "tiki_clean.jsonl")
with open(out, "w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

report = {
    "input_rows": len(rows), "bad_json_lines": bad_json,
    "kept": len(kept), "dropped_total": len(rows) - len(kept),
    "dropped_by_reason": dict(drop),
    "level2_groups": len({(r["primary_category_path"].split("/") + ["?"] * 3)[2] for r in kept}),
    "leaf_categories": len({r["primary_category_name"] for r in kept}),
}
with open(os.path.join(args.outdir, "clean_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
