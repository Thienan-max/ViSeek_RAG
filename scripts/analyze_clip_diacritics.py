# -*- coding: utf-8 -*-
"""Phân tích: CLIP gốc kém dần khi tên sản phẩm càng nhiều chữ tiếng Việt có dấu, còn LAION gần như không đổi.

Dùng embedding đã cache (không tính lại ảnh):
  data/cache/openai_{img,txt}_n5000.npy   (từ eval_screening.py --models openai --n 5000)
  data/embeddings/laion_xlmr/{img,txt}_all.npy (từ build_index.py)
Mẫu: 5,000 sản phẩm, RandomState(42), giống eval_screening.py. Ra reports/phase7_clip_diacritics.json
    python scripts/analyze_clip_diacritics.py
"""
import json, os, re, sys, unicodedata

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"), encoding="utf-8")]
idx = np.random.RandomState(42).choice(len(rows), 5000, replace=False)
names = [rows[i]["name"] for i in idx]
C, E = os.path.join(ROOT, "data", "cache"), os.path.join(ROOT, "data", "embeddings", "laion_xlmr")
clip_i, clip_t = np.load(os.path.join(C, "openai_img_n5000.npy")), np.load(os.path.join(C, "openai_txt_n5000.npy"))
la_i, la_t = np.load(os.path.join(E, "img_all.npy"))[idx], np.load(os.path.join(E, "txt_all.npy"))[idx]


def ranks(t, i):
    s = t @ i.T
    return (s > np.diag(s)[:, None]).sum(1) + 1


rc, rl = ranks(clip_t, clip_i), ranks(la_t, la_i)


def diac_ratio(s):
    """Tỉ lệ chữ cái có dấu (kể cả đ) trong tên."""
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if unicodedata.normalize("NFD", c) != c or c.lower() == "đ") / len(letters)


def ascii_word_ratio(s):
    """Tỉ lệ từ ASCII dài >= 3 ký tự, không phải số (thương hiệu, mã model, từ tiếng Anh)."""
    w = re.findall(r"\w+", s)
    return sum(1 for x in w if x.isascii() and len(x) >= 3 and not x.isdigit()) / max(1, len(w))


def strat(key, edges):
    out = []
    for lo, hi in edges:
        m = (key >= lo) & (key < hi)
        if m.sum() < 30:
            continue
        out.append({"nhom": f"[{lo:.2f},{hi:.2f})", "n": int(m.sum()),
                    "clip_R@1": round(100 * float((rc[m] <= 1).mean()), 1), "clip_R@10": round(100 * float((rc[m] <= 10).mean()), 1),
                    "laion_R@1": round(100 * float((rl[m] <= 1).mean()), 1), "laion_R@10": round(100 * float((rl[m] <= 10).mean()), 1)})
    return out


dr = np.array([diac_ratio(n) for n in names])
lw = np.array([ascii_word_ratio(n) for n in names])
spear = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
res = {
    "theo_ty_le_ky_tu_co_dau": strat(dr, [(0, .05), (.05, .15), (.15, .25), (.25, .35), (.35, 1.01)]),
    "theo_ty_le_tu_ascii": strat(lw, [(0, .15), (.15, .30), (.30, .5), (.5, 1.01)]),
    "tuong_quan_hang_vs_ty_le_dau": {"clip": round(spear(dr, rc), 2), "laion": round(spear(dr, rl), 2)},
}
os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, "reports", "phase7_clip_diacritics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for k in ("theo_ty_le_ky_tu_co_dau", "theo_ty_le_tu_ascii"):
    print(k)
    for r in res[k]:
        print("  ", r)
print("tương quan:", res["tuong_quan_hang_vs_ty_le_dau"])
