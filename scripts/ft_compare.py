# -*- coding: utf-8 -*-
"""Fine-tune bước 5: gộp kết quả test của mọi run thành bảng + kiểm định cặp McNemar (top-1) so với zero-shot.

    python -X utf8 scripts/ft_compare.py
Ra: reports/ft/summary.json và in bảng markdown.
"""
import json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import FT_DIR, ROOT

RUNS = ["zero_shot", "head", "inbatch_l4", "kg_l4", "gallery_l4"]
RUNS = [r for r in RUNS if os.path.exists(os.path.join(ROOT, "reports", "ft", f"{r}.json"))]
res = {r: json.load(open(os.path.join(ROOT, "reports", "ft", f"{r}.json"), encoding="utf-8")) for r in RUNS}
rk = {r: np.load(os.path.join(FT_DIR, "runs", r, "test_ranks.npz")) for r in RUNS}


def mcnemar(a, b):
    """a, b: mảng bool đúng@1. Trả (b đúng-a sai, a đúng-b sai, p hai phía chính xác)."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    if n == 0: return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return n01, n10, min(1.0, p)


summary = {}
print("| Run | Chữ→ảnh R@1 (có dấu) | R@10 | Bỏ dấu R@1 | R@10 | Ảnh→chữ R@1 | Toàn 57k R@1 | R@10 | DM→ảnh P@10 (dấu/không) | DM→tên P@10 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in RUNS:
    x = res[r]
    ci = lambda k: f"{x[k]['R@1']:.2f} [{x[k]['R@1_ci95'][0]:.1f}–{x[k]['R@1_ci95'][1]:.1f}]"
    print(f"| {r} | {ci('t2i_test_orig')} | {x['t2i_test_orig']['R@10']:.2f} | {ci('t2i_test_noacc')} | {x['t2i_test_noacc']['R@10']:.2f} | "
          f"{x['i2t_test']['R@1']:.2f} | {x['t2i_full_orig']['R@1']:.2f} | {x['t2i_full_orig']['R@10']:.2f} | "
          f"{x['cat_img_orig']['P@10_leaf']:.2f} / {x['cat_img_noacc']['P@10_leaf']:.2f} | {x['cat_txt_orig']['P@10_leaf']:.2f} / {x['cat_txt_noacc']['P@10_leaf']:.2f} |")
    if r != "zero_shot":
        summary[r] = {}
        for k in ("t2i_test_orig", "t2i_test_noacc", "i2t_test", "t2i_full_orig"):
            n01, n10, p = mcnemar(rk["zero_shot"][k] < 1, rk[r][k] < 1)
            summary[r][k] = {"delta_R@1": x[k]["R@1"] - res["zero_shot"][k]["R@1"], "fixed": n01, "broken": n10, "p": p}
print()
for r, d in summary.items():
    print(r, "; ".join(f"{k}: Δ{v['delta_R@1']:+.2f} (sửa {v['fixed']}, hỏng {v['broken']}, p={v['p']:.1e})" for k, v in d.items()))
json.dump({"runs": res, "mcnemar_vs_zero_shot": summary}, open(os.path.join(ROOT, "reports", "ft", "summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
