# -*- coding: utf-8 -*-
"""Fine-tune bước 4: đánh giá trên tập TEST (5,000 sp, không dùng khi train/chọn checkpoint).

    python -X utf8 scripts/ft_eval.py --run zero_shot
    python -X utf8 scripts/ft_eval.py --run inbatch_l4

Chỉ số:
  t2i_test  : tên -> ảnh, gallery = 5,000 ảnh test (giống thiết lập GĐ 3), bản có dấu và bỏ dấu
  i2t_test  : ảnh -> tên, gallery = 5,000 tên test (có dấu)
  t2i_full  : tên test -> ảnh, gallery = toàn bộ 57,031 ảnh
  category  : 300 tên danh mục lá (như eval_hybrid.py, có dấu/bỏ dấu) -> top-10 trên 57k ảnh và 57k tên;
              P@10 cùng danh mục lá. Đây là truy vấn KHÁC KIỂU tên sản phẩm -> đo xem có "quên" không.
Khoảng tin cậy 95% cho R@1 bằng bootstrap 1,000 lần. Lưu cả rank từng truy vấn để so sánh cặp.
Ra: reports/ft/<run>.json, data/finetune/runs/<run>/txt_{orig,noacc}.npy
"""
import argparse, json, os, sys, time

import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents
from ft_common import FT_DIR, HiddenCache, ROOT, leaf_of, load_model, load_rows, run_top, top_of
from kg import KnowledgeGraph

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--cache_start", type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
run_dir = os.path.join(FT_DIR, "runs", args.run); os.makedirs(run_dir, exist_ok=True)
os.makedirs(os.path.join(ROOT, "reports", "ft"), exist_ok=True)

rows = load_rows(); N = len(rows)
split = json.load(open(os.path.join(FT_DIR, "split.json")))
test = np.array(split["test"])
img = torch.from_numpy(np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy")))
model, _, tok = load_model()
step = None
if args.run != "zero_shot":
    ck = torch.load(os.path.join(run_dir, "best.pt"), weights_only=False)
    missing, unexpected = model.text.load_state_dict(ck["state"], strict=False)
    assert not unexpected and len(ck["state"]) > 0, unexpected
    step = ck["step"]
    print(f"nạp {len(ck['state'])} tensor từ bước {step}", flush=True)
model.eval()


@torch.no_grad()
def encode_titles(variant):
    c = HiddenCache(os.path.join(FT_DIR, f"cache_L{args.cache_start}_{variant}"))
    out = np.zeros((N, 512), dtype=np.float32); order = np.argsort(c.len)
    for s in range(0, N, 256):
        b = order[s:s + 256]; h, am = c.batch(b)
        out[b] = run_top(model, h, am, args.cache_start).numpy()
    return out


@torch.no_grad()
def encode_queries(texts):
    ids = tok(texts); ids = ids[:, : int((ids != 1).sum(1).max())]
    return F.normalize(model.encode_text(ids), dim=-1)


def ranks(q, g, pos):
    """q [n,d], g [m,d], pos[k] = chỉ số đáp án đúng trong g. Trả rank (0 = đứng đầu)."""
    out = []
    for s in range(0, len(q), 1024):
        sc = q[s:s + 1024] @ g.T
        out.append((sc > sc[torch.arange(sc.shape[0]), pos[s:s + 1024]][:, None]).sum(1))
    return torch.cat(out).numpy()


def summ(r):
    bs = np.random.RandomState(0).randint(0, len(r), (1000, len(r)))
    r1 = (r[bs] < 1).mean(1) * 100
    return {"R@1": float((r < 1).mean() * 100), "R@1_ci95": [float(np.percentile(r1, 2.5)), float(np.percentile(r1, 97.5))],
            "R@5": float((r < 5).mean() * 100), "R@10": float((r < 10).mean() * 100), "MRR": float((1 / (r + 1)).mean())}


t0 = time.time()
txt = {v: encode_titles(v) for v in ("orig", "noacc")}
for v in txt: np.save(os.path.join(run_dir, f"txt_{v}.npy"), txt[v])
print(f"mã hoá 2×{N:,} tên: {time.time() - t0:.0f}s", flush=True)

res = {"run": args.run, "step": step, "n_test": len(test)}
g_test = img[test]; pos = torch.arange(len(test))
rk = {}
for v in ("orig", "noacc"):
    rk[f"t2i_test_{v}"] = ranks(torch.from_numpy(txt[v][test]), g_test, pos)
    res[f"t2i_test_{v}"] = summ(rk[f"t2i_test_{v}"])
rk["i2t_test"] = ranks(g_test, torch.from_numpy(txt["orig"][test]), pos)
res["i2t_test"] = summ(rk["i2t_test"])
for v in ("orig", "noacc"):
    rk[f"t2i_full_{v}"] = ranks(torch.from_numpy(txt[v][test]), img, torch.from_numpy(test))
    res[f"t2i_full_{v}"] = summ(rk[f"t2i_full_{v}"])

# ---- truy vấn tên danh mục (giống eval_hybrid.py: RandomState(0), lá >= 10 sp, 300 lá) ----
cats = json.load(open(os.path.join(ROOT, "data", "kg", "categories.json"), encoding="utf-8"))
kg = KnowledgeGraph(rows, cats)
rs0 = np.random.RandomState(0)
leaves = [c for c, v in kg.by_leaf.items() if len(v) >= 10 and kg.cat_name.get(c)]
leaves = [leaves[i] for i in rs0.choice(len(leaves), min(300, len(leaves)), replace=False)]
leaf_arr = np.array([kg.leaf(i) for i in range(N)]); top_arr = np.array([kg.top(i) for i in range(N)])
txt_all = torch.from_numpy(txt["orig"])
for v in ("orig", "noacc"):
    names = [kg.cat_name[c] if v == "orig" else strip_accents(kg.cat_name[c]) for c in leaves]
    q = encode_queries(names)
    for gname, g in (("img", img), ("txt", txt_all)):
        top10 = (q @ g.T).topk(10, dim=1).indices.numpy()
        res[f"cat_{gname}_{v}"] = {
            "P@10_leaf": float(np.mean([(leaf_arr[t] == c).mean() for t, c in zip(top10, leaves)]) * 100),
            "P@10_top": float(np.mean([(top_arr[t] == kg.chain[kg.by_leaf[c][0]][0]).mean() for t, c in zip(top10, leaves)]) * 100)}

np.savez_compressed(os.path.join(run_dir, "test_ranks.npz"), **rk)
json.dump(res, open(os.path.join(ROOT, "reports", "ft", f"{args.run}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
f = lambda k: f"{res[k]['R@1']:.2f} [{res[k]['R@1_ci95'][0]:.1f}-{res[k]['R@1_ci95'][1]:.1f}] R@10 {res[k]['R@10']:.2f}"
print(f"[{args.run}] t2i test có dấu R@1 {f('t2i_test_orig')}\n  bỏ dấu R@1 {f('t2i_test_noacc')}\n  i2t R@1 {f('i2t_test')}\n"
      f"  toàn 57k có dấu R@1 {f('t2i_full_orig')}\n  danh mục P@10 lá (ảnh) có dấu {res['cat_img_orig']['P@10_leaf']:.2f} / bỏ dấu {res['cat_img_noacc']['P@10_leaf']:.2f}; "
      f"(tên) {res['cat_txt_orig']['P@10_leaf']:.2f} / {res['cat_txt_noacc']['P@10_leaf']:.2f}  | {time.time() - t0:.0f}s", flush=True)
