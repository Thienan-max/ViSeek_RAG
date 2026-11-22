# -*- coding: utf-8 -*-
"""Đóng gói tiki_final.jsonl + ảnh tương ứng thành zip để upload Kaggle.

Kế thừa Do an refactor/scripts/pack_data.py, cải tiến:
  - ZIP_STORED: lần 1 ghi chú "STORED" nhưng code dùng DEFLATED; JPEG đã nén nên deflate
    chỉ tốn CPU mà không giảm dung lượng đáng kể
  - chỉ nén các ảnh có trong metadata (lần 1 nén mọi *.jpg trong thư mục)
  - kiểm tra sau khi nén: testzip() và đối chiếu tên file với metadata (lần 1 chỉ đếm số lượng)

    python scripts/pack_data.py
"""
import argparse, json, os, sys, zipfile

from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--meta", default=os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"))
ap.add_argument("--images", default=os.path.join(ROOT, "data", "images"))
ap.add_argument("--out", default=os.path.join(ROOT, "data", "kaggle_dataset.zip"))
ap.add_argument("--extra", nargs="*", default=[], help="file thêm vào gốc zip, vd data/finetune/split.json (v4)")
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.meta, encoding="utf-8") if l.strip()]
names = [r["image_file"] for r in rows]
missing = [n for n in names if not os.path.exists(os.path.join(args.images, n))]
if missing:
    sys.exit(f"[LỖI] {len(missing)} ảnh trong metadata không tồn tại, ví dụ {missing[:3]}. Chạy validate_dataset.py trước.")

with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(args.meta, arcname="tiki_final.jsonl")
    for p in args.extra:
        zf.write(p, arcname=os.path.basename(p))
    for n in tqdm(names, desc="Đóng gói", unit="ảnh"):
        zf.write(os.path.join(args.images, n), arcname=f"images/{n}")

with zipfile.ZipFile(args.out) as zf:
    bad = zf.testzip()
    in_zip = {n[len("images/"):] for n in zf.namelist() if n.startswith("images/")}
    extra_ok = all(os.path.basename(p) in zf.namelist() for p in args.extra)
ok = bad is None and in_zip == set(names) and len(in_zip) == len(rows) and extra_ok
print(f"{args.out}: {os.path.getsize(args.out) / 2**20:.1f} MB | ảnh {len(in_zip):,}/{len(rows):,} | "
      f"{'OK, tên file khớp 100% với metadata' if ok else 'KHÔNG KHỚP, kiểm tra lại'}")
sys.exit(0 if ok else 1)
