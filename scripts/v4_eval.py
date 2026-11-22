# -*- coding: utf-8 -*-
"""v4: so sánh công bằng 4 bộ mã hoá ảnh–chữ (zero-shot) + mốc LAION fine-tune (v3).

    python -X utf8 scripts/v4_eval.py                      # mặc định đọc data/v4 (giải nén v4_embeddings.zip)

Vào:
  data/v4/<model>/{img,txt_orig,txt_noacc}.npy   (laion, clip, siglip2, visiglip; từ kaggle/v4_encode.py)
  data/v4/clip_en/{txt_en,idx}.npy                (CLIP gốc + dịch tên val/test sang tiếng Anh: translate-test)
  data/kaggle_v4.zip -> tiki_final.jsonl, split.json (cùng split với v3: train 50,031 / val 2,000 / test 5,000)
  (tuỳ chọn) --ft_txt: txt_{orig,noacc}.npy của LAION fine-tune gallery_l4 (v3) làm mốc, dùng ảnh LAION

Quy trình (đã chốt trước khi xem số):
  1. VAL (2,000, kho ảnh = 2,000 ảnh val): chọn đối thủ giữa siglip2 và visiglip theo t2i R@1 có dấu.
     Chỉ số này là tiêu chí DUY NHẤT để chọn; McNemar trên val đi kèm để biết khác biệt có chắc không.
  2. TEST (5,000): báo cáo mọi mô hình; kho ảnh 5k -> 10k -> 25k -> 57,031 (thêm ảnh nhiễu từ ngoài test,
     tập lồng nhau, seed cố định). Hai cách chấm:
       - strict : đúng khi đứng đầu là CHÍNH sản phẩm đó
       - nhóm   : đúng khi đứng đầu là sản phẩm CÙNG NHÓM gần trùng (ảnh cos>=0.95 theo LAION hoặc tên trùng
                  sau bỏ dấu, như ft_split.py). Nhóm không bao giờ vắt qua train/val/test nên mọi bạn cùng
                  nhóm của truy vấn test đều nằm trong kho ở mọi kích thước.
  3. Bootstrap 1,000 lần (CI 95% của R@1), McNemar chính xác hai phía so với LAION zero-shot.
Ra: reports/v4/eval.json, reports/v4/eval.md
"""
import argparse, io, json, math, os, re, sys, time, zipfile

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V3_RUNS = os.path.join(os.path.dirname(ROOT), "đồ án refactor lần 2", "data", "finetune", "runs", "gallery_l4")
ap = argparse.ArgumentParser()
ap.add_argument("--emb", default=os.path.join(ROOT, "data", "v4"))
ap.add_argument("--zip", default=os.path.join(ROOT, "data", "kaggle_v4.zip"))
ap.add_argument("--ft_txt", default=V3_RUNS, help="thư mục txt_{orig,noacc}.npy của LAION fine-tune; '' để bỏ")
ap.add_argument("--img_thr", type=float, default=0.95)
ap.add_argument("--galleries", type=int, nargs="+", default=[5000, 10000, 25000, 57031])
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out", default=os.path.join(ROOT, "reports", "v4"))
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
T0 = time.time()
log = lambda m: print(f"[{time.time() - T0:5.0f}s] {m}", flush=True)

# ---------------- dữ liệu ----------------
with zipfile.ZipFile(args.zip) as zf:
    rows = [json.loads(l) for l in io.TextIOWrapper(zf.open("tiki_final.jsonl"), encoding="utf-8") if l.strip()]
    split = json.load(zf.open("split.json"))
N = len(rows)
val, test = np.array(split["val"]), np.array(split["test"])
log(f"{N:,} sản phẩm | val {len(val):,} | test {len(test):,}")


def load(m):
    d = os.path.join(args.emb, m)
    e = {k: np.load(os.path.join(d, f"{k}.npy")).astype(np.float32) for k in ("img", "txt_orig", "txt_noacc")}
    assert all(v.shape[0] == N and np.isfinite(v).all() for v in e.values()), m
    e["meta"] = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    return e


BASE = ["laion", "clip", "siglip2", "visiglip"]
M = {m: load(m) for m in BASE}
# translate-test: chỉ có tên val+test -> đặt vào mảng N dòng (dòng khác = NaN để lỡ dùng là lộ ngay)
en, en_idx = np.load(os.path.join(args.emb, "clip_en", "txt_en.npy")), np.load(os.path.join(args.emb, "clip_en", "idx.npy"))
assert set(np.concatenate([val, test])) <= set(en_idx.tolist())
txt_en = np.full((N, en.shape[1]), np.nan, np.float32); txt_en[en_idx] = en
M["clip_en"] = {"img": M["clip"]["img"], "txt_orig": txt_en, "meta": {"note": "CLIP gốc, tên dịch vi->en bằng vinai-translate-vi2en-v2"}}
if args.ft_txt and os.path.exists(os.path.join(args.ft_txt, "txt_orig.npy")):
    M["laion_ft"] = {"img": M["laion"]["img"], "meta": {"note": "LAION fine-tune LiT gallery_l4 (v3)"},
                     **{k: np.load(os.path.join(args.ft_txt, f"{k}.npy")).astype(np.float32) for k in ("txt_orig", "txt_noacc")}}

def partial(d, k):
    """txt chỉ có cho val+test (idx.npy) -> mảng N dòng, dòng khác NaN."""
    x, ix = np.load(os.path.join(d, f"{k}.npy")).astype(np.float32), np.load(os.path.join(d, "idx.npy"))
    out = np.full((N, x.shape[1]), np.nan, np.float32); out[ix] = x
    return out


# fine-tune v4 (kaggle/v4_finetune.py): data/v4/ft/<model>_s<seed>/
FT_RUNS = {}
ft_root = os.path.join(args.emb, "ft")
for d in sorted(os.listdir(ft_root)) if os.path.isdir(ft_root) else []:
    p = os.path.join(ft_root, d)
    if not os.path.exists(os.path.join(p, "log.json")): continue
    L = json.load(open(os.path.join(p, "log.json"), encoding="utf-8"))
    key = f"{L['model']}_ft_s{L['seed']}"
    M[key] = {"img": M[L["model"]]["img"], "txt_orig": partial(p, "txt_orig"), "txt_noacc": partial(p, "txt_noacc"),
              "meta": {"note": f"fine-tune LiT v4, best step {L['best_step']}, {L['train_min']:.1f} phút",
                       "params_total": L["trainable_params"]}}
    FT_RUNS.setdefault(L["model"], []).append(key)
log("mô hình: " + ", ".join(f"{m} ({v['img'].shape[1]}d)" for m, v in M.items()))

# ---------------- nhóm gần trùng (tính lại như ft_split.py) ----------------
parent = np.arange(N)
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b):
    a, b = find(a), find(b)
    if a != b: parent[max(a, b)] = min(a, b)

by_name = {}
for i, r in enumerate(rows):
    k = re.sub(r"\s+", " ", strip_accents(r["name"]).lower()).strip()
    if k in by_name: union(by_name[k], i)
    else: by_name[k] = i
img_l = np.ascontiguousarray(M["laion"]["img"])
index = faiss.IndexFlatIP(img_l.shape[1]); index.add(img_l)
for lo in range(0, N, 4096):
    lims, _, I = index.range_search(img_l[lo:lo + 4096], args.img_thr)
    for q in range(len(lims) - 1):
        for j in I[lims[q]:lims[q + 1]]:
            if j != lo + q: union(lo + q, int(j))
gid = np.array([find(i) for i in range(N)])
in_test = np.zeros(N, bool); in_test[test] = True
for part in (val, test):  # kiểm tra: nhóm không vắt qua split (nếu vắt -> nhóm tính lại khác lúc chia)
    inside = np.zeros(N, bool); inside[part] = True
    assert inside[np.isin(gid, gid[part])].all(), "nhóm vắt qua split: kiểm tra lại embedding LAION/ngưỡng"
gsize = np.bincount(gid, minlength=N)
log(f"nhóm: test có {(gsize[gid[test]] > 1).sum():,}/{len(test):,} sp nằm trong nhóm >1 (không vắt qua split: OK)")

# ---------------- kho ảnh lồng nhau ----------------
rest = np.setdiff1d(np.arange(N), test)
rest = rest[np.random.RandomState(2026).permutation(len(rest))]
GAL = {g: np.concatenate([test, rest[: g - len(test)]]) for g in args.galleries if len(test) <= g <= N}


def ranks(q, g, pos, qg, gg):
    """q [n,d] truy vấn, g [m,d] kho; pos[k] = vị trí đáp án trong kho; qg/gg = id nhóm.
    Trả (rank strict, rank nhóm); 0 = đứng đầu. Rank nhóm = số phần tử ngoài nhóm có điểm cao hơn bạn cùng nhóm tốt nhất."""
    rs, rg = [], []
    for s in range(0, len(q), 512):
        S = q[s:s + 512] @ g.T
        own = S[np.arange(S.shape[0]), pos[s:s + 512]]
        rs.append((S > own[:, None]).sum(1))
        best = np.where(gg[None, :] == qg[s:s + 512, None], S, -np.inf).max(1)
        rg.append((S > best[:, None]).sum(1))
    return np.concatenate(rs), np.concatenate(rg)


def summ(r):
    bs = np.random.RandomState(0).randint(0, len(r), (args.boot, len(r)))
    r1 = (r[bs] < 1).mean(1) * 100
    return {"R@1": float((r < 1).mean() * 100), "R@1_ci95": [float(np.percentile(r1, 2.5)), float(np.percentile(r1, 97.5))],
            "R@5": float((r < 5).mean() * 100), "R@10": float((r < 10).mean() * 100), "MRR": float((1 / (r + 1)).mean())}


def mcnemar(a, b):
    """a, b: bool đúng@1 trên cùng truy vấn. Trả (b đúng-a sai, a đúng-b sai, p hai phía chính xác)."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum()); n = n01 + n10
    if n == 0: return n01, n10, 1.0
    p = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n * 2
    return n01, n10, min(1.0, p)


def variants(m):
    return ["en"] if m == "clip_en" else ["orig", "noacc"]


def txt_of(m, v):
    return M[m]["txt_orig" if v in ("orig", "en") else "txt_noacc"]


res, RK = {"val": {}, "test": {}}, {}

# ---------------- 1. VAL: chọn đối thủ ----------------
for m in M:
    for v in variants(m):
        pos = np.arange(len(val))
        rs, rg = ranks(txt_of(m, v)[val], M[m]["img"][val], pos, gid[val], gid[val])
        RK[("val", m, v)] = rs
        res["val"][f"{m}/{v}"] = {"strict": summ(rs), "group": summ(rg)}
a, b = RK[("val", "siglip2", "orig")] < 1, RK[("val", "visiglip", "orig")] < 1
n01, n10, p = mcnemar(a, b)
pick = "siglip2" if a.mean() >= b.mean() else "visiglip"
res["selection"] = {"criterion": "val t2i R@1 có dấu (strict)", "siglip2": float(a.mean() * 100), "visiglip": float(b.mean() * 100),
                    "visiglip_right_siglip2_wrong": n01, "siglip2_right_visiglip_wrong": n10, "p_mcnemar": p, "pick": pick}
log(f"VAL chọn đối thủ: siglip2 {a.mean() * 100:.2f} vs visiglip {b.mean() * 100:.2f} (McNemar p={p:.1e}) -> {pick}")

# ---------------- 2. TEST ----------------
for m in M:
    for v in variants(m):
        q = txt_of(m, v)[test]
        for g, G in GAL.items():
            pos = np.arange(len(test))  # test đứng đầu kho nên vị trí đáp án = thứ tự trong test
            rs, rg = ranks(q, M[m]["img"][G], pos, gid[test], gid[G])
            RK[("t2i", m, v, g)] = rs, rg
            res["test"][f"t2i/{m}/{v}/{g}"] = {"strict": summ(rs), "group": summ(rg)}
    # ảnh -> tên (kho 5k tên test, có dấu / tiếng Anh)
    v0 = variants(m)[0]
    rs, rg = ranks(M[m]["img"][test], txt_of(m, v0)[test], np.arange(len(test)), gid[test], gid[test])
    RK[("i2t", m, v0)] = rs, rg
    res["test"][f"i2t/{m}/{v0}/5000"] = {"strict": summ(rs), "group": summ(rg)}
    log(f"test xong {m}")

# McNemar so với LAION zero-shot (có dấu), kho 5k và 57k, cả strict lẫn nhóm
res["mcnemar_vs_laion"] = {}
for m in M:
    if m == "laion": continue
    for v in variants(m):
        for g in (min(GAL), max(GAL)):
            for j, kind in enumerate(("strict", "group")):
                base = RK[("t2i", "laion", "orig" if v == "en" else v, g)][j] < 1  # cùng biến thể với LAION
                cur = RK[("t2i", m, v, g)][j] < 1
                n01, n10, p = mcnemar(base, cur)
                res["mcnemar_vs_laion"][f"{m}/{v}/{g}/{kind}"] = {"delta": float((cur.mean() - base.mean()) * 100),
                                                                  "fixed": n01, "broken": n10, "p": p}
# translate-test: CLIP tiếng Việt vs CLIP + dịch
for g in (min(GAL), max(GAL)):
    n01, n10, p = mcnemar(RK[("t2i", "clip", "orig", g)][0] < 1, RK[("t2i", "clip_en", "en", g)][0] < 1)
    res[f"translate_test_{g}"] = {"fixed": n01, "broken": n10, "p": p}
# fine-tune v4: trung bình ± độ lệch chuẩn qua seed; McNemar SigLIP2-FT vs LAION-FT cùng seed
res["ft_summary"], res["ft_pairs"] = {}, {}
for base, keys in FT_RUNS.items():
    for v in ("orig", "noacc"):
        for g in (min(GAL), max(GAL)):
            x = np.array([res["test"][f"t2i/{k}/{v}/{g}"]["strict"]["R@1"] for k in keys])
            res["ft_summary"][f"{base}/{v}/{g}"] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                                                    "n_seeds": len(x), "per_seed": x.tolist()}
for k in FT_RUNS.get("siglip2", []):
    s = k.split("_ft_s")[1]; o = f"laion_ft_s{s}"
    if o not in M: continue
    for v in ("orig", "noacc"):
        for g in (min(GAL), max(GAL)):
            n01, n10, p = mcnemar(RK[("t2i", o, v, g)][0] < 1, RK[("t2i", k, v, g)][0] < 1)
            res["ft_pairs"][f"seed{s}/{v}/{g}"] = {"siglip2_right_laion_wrong": n01, "laion_right_siglip2_wrong": n10, "p": p}
res["meta"] = {m: {k: M[m]["meta"].get(k) for k in ("params_total", "dim", "image_s", "text_s", "revision", "note") if k in M[m]["meta"]}
               for m in M}
res["groups"] = {"img_thr": args.img_thr, "test_in_multi_groups": int((gsize[gid[test]] > 1).sum())}
json.dump(res, open(os.path.join(args.out, "eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
np.savez_compressed(os.path.join(args.out, "test_ranks.npz"),
                    **{"|".join(map(str, k)) + f"|{j}": r for k, v in RK.items() if k[0] != "val" for j, r in enumerate(v)})

# ---------------- bảng markdown ----------------
NAME = {"laion": "LAION XLM-R B/32", "clip": "CLIP B/32 (OpenAI)", "clip_en": "CLIP B/32 + dịch sang Anh",
        "siglip2": "SigLIP 2 B/16-256", "visiglip": "ViSigLIP-OT", "laion_ft": "LAION fine-tune (v3, mốc)"}
nm = lambda m: NAME.get(m) or f"{NAME[m.split('_ft_s')[0]]} FT v4 seed {m.split('_ft_s')[1]}"
f1 = lambda d: f"{d['R@1']:.2f} [{d['R@1_ci95'][0]:.1f}–{d['R@1_ci95'][1]:.1f}]"
L = ["# v4: so sánh bộ mã hoá (zero-shot)\n", f"Chọn đối thủ trên VAL theo t2i R@1 có dấu: **{pick}** "
     f"(siglip2 {res['selection']['siglip2']:.2f} vs visiglip {res['selection']['visiglip']:.2f}, McNemar p={res['selection']['p_mcnemar']:.1e}).\n",
     "## VAL 2.000 (kho 2.000 ảnh val), chữ→ảnh\n", "| Mô hình | R@1 có dấu | R@1 bỏ dấu | R@10 có dấu |", "|---|---|---|---|"]
for m in M:
    v = variants(m)
    o = res["val"][f"{m}/{v[0]}"]["strict"]; n = res["val"].get(f"{m}/noacc", {}).get("strict")
    L.append(f"| {nm(m)} | {f1(o)} | {f1(n) if n else '–'} | {o['R@10']:.2f} |")
L += ["\n## TEST 5.000, chữ→ảnh, R@1 strict / đúng nhóm theo kích thước kho ảnh\n",
      "| Mô hình | Biến thể | " + " | ".join(f"{g:,}" for g in GAL) + " | R@10 (57k) | Ảnh→chữ R@1 |",
      "|---|---|" + "---|" * (len(GAL) + 2)]
for m in M:
    for v in variants(m):
        cells = [f"{res['test'][f't2i/{m}/{v}/{g}']['strict']['R@1']:.2f} / {res['test'][f't2i/{m}/{v}/{g}']['group']['R@1']:.2f}" for g in GAL]
        i2t = res["test"].get(f"i2t/{m}/{v}/5000")
        L.append(f"| {nm(m)} | {v} | " + " | ".join(cells) + f" | {res['test'][f't2i/{m}/{v}/{max(GAL)}']['strict']['R@10']:.2f} | "
                 + (f"{i2t['strict']['R@1']:.2f}" if i2t else "–") + " |")
L += ["\n## McNemar so với LAION zero-shot cùng biến thể (strict; bản dịch Anh so với LAION có dấu)\n", "| So sánh | Kho | Δ R@1 | sửa / hỏng | p |", "|---|---|---|---|---|"]
for k, d in res["mcnemar_vs_laion"].items():
    if k.endswith("strict"):
        m, v, g, _ = k.split("/")
        L.append(f"| {nm(m)} ({v}) | {int(g):,} | {d['delta']:+.2f} | {d['fixed']} / {d['broken']} | {d['p']:.1e} |")
if res["ft_summary"]:
    L += ["\n## Fine-tune v4 (cùng công thức LiT), TEST chữ→ảnh R@1 strict, trung bình ± sd qua seed\n",
          "| Mô hình | Có dấu 5k | Có dấu 57k | Bỏ dấu 5k | Bỏ dấu 57k | Số seed |", "|---|---|---|---|---|---|"]
    for base in FT_RUNS:
        c = [res["ft_summary"][f"{base}/{v}/{g}"] for v in ("orig", "noacc") for g in (min(GAL), max(GAL))]
        L.append(f"| {NAME[base]} FT | " + " | ".join(f"{d['mean']:.2f} ± {d['sd']:.2f}" for d in c) + f" | {c[0]['n_seeds']} |")
    if res["ft_pairs"]:
        L += ["\nMcNemar SigLIP 2-FT so với LAION-FT cùng seed (SigLIP đúng-LAION sai / ngược lại, p):\n"]
        L += [f"- {k}: {d['siglip2_right_laion_wrong']} / {d['laion_right_siglip2_wrong']}, p={d['p']:.1e}" for k, d in res["ft_pairs"].items()]
L.append("\n## Thông số mô hình\n\n| Mô hình | Tham số | Chiều | Mã hoá 57k ảnh (s, T4) |\n|---|---|---|---|")
for m in BASE:
    mm = res["meta"][m]
    L.append(f"| {nm(m)} | {mm.get('params_total', 0) / 1e6:.0f}M | {mm.get('dim')} | {mm.get('image_s')} |")
open(os.path.join(args.out, "eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
log("HẾT")
