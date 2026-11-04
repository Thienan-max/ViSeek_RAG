# -*- coding: utf-8 -*-
"""Lấy tên các category cha còn thiếu (file sản phẩm chỉ có tên category lá).

Gộp tên đã biết (category lá trong dữ liệu) với tên lấy từ api.tiki.vn/v2/categories/{id}
cho các id còn thiếu. Gọi tuần tự, có cache và resume. Ra: data/kg/categories.json
    {id: {"name": ..., "parent_id": ...}}
"""
import json, os, sys, time

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "kg", "categories.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"), encoding="utf-8")]
cats = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
need = set()
for r in rows:
    ids = r["primary_category_path"].split("/")
    cats.setdefault(ids[-1], {"name": r["primary_category_name"], "parent_id": ids[-2] if len(ids) > 1 else None})
    need.update(ids)
missing = sorted(i for i in need if i not in cats)
print(f"id cần: {len(need)} | đã biết: {len(need) - len(missing)} | cần gọi API: {len(missing)}", flush=True)

s = requests.Session()
s.headers.update({"User-Agent": "Tiki/4.88.0 (Android 13; Samsung Galaxy S23)", "Accept": "application/json"})
failed = []
for n, cid in enumerate(missing, 1):
    try:
        r = s.get(f"https://api.tiki.vn/v2/categories/{cid}", timeout=15)
        if r.status_code == 200:
            j = r.json()
            cats[cid] = {"name": j["name"], "parent_id": str(j["parent_id"]) if j.get("parent_id") else None}
        elif r.status_code == 404:
            cats[cid] = {"name": None, "parent_id": None}  # id ảo (vd gốc "1")
        elif r.status_code == 429:
            time.sleep(5); failed.append(cid)
        else:
            failed.append(cid)
    except Exception:
        failed.append(cid)
    if n % 100 == 0:
        json.dump(cats, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"  {n}/{len(missing)}", flush=True)
    time.sleep(0.25)

json.dump(cats, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
still = [i for i in need if i not in cats]
print(f"xong. lỗi tạm thời (chạy lại để thử tiếp): {len(failed)} | vẫn thiếu: {len(still)} -> {OUT}")
