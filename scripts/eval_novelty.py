# -*- coding: utf-8 -*-
"""Bước 1 tính năng "ảnh lạ": độ tương đồng cao nhất với kho có tách được sản phẩm có/không có trong kho không?
Ra reports/phase9_novelty.json

Không có ảnh thật của sản phẩm "chưa có trong kho", nên giả lập bằng cách CHE bớt chỉ mục:
  co_trong_kho : ảnh người dùng của một sản phẩm có trong kho (giữ nguyên chỉ mục)
  sp_moi       : che chính sản phẩm đó + các bản gần trùng (cùng ảnh, khác người bán): "mẫu mới, loại hàng đã có"
  danh_muc_moi : che toàn bộ danh mục lá của nó: "loại hàng chưa có"
  nganh_moi    : che toàn bộ nhóm ngành gốc: "ngành hàng chưa có"
Ảnh người dùng giả lập bằng biến đổi ảnh Tiki ở hai mức: nhe (cắt, màu, JPEG) và manh (thêm xoay, mờ, nền màu).

    python -X utf8 scripts/eval_novelty.py            # N=1000
"""
import io, json, os, sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg as kgmod

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = kgmod.ROOT
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DUP_COS = 0.95   # hai ảnh trong kho có cos > 0.95 coi là cùng một sản phẩm (đăng lại bởi người bán khác)

kg = kgmod.load(ROOT); rows = kg.rows
E = np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy"))
rs = np.random.RandomState(42)
sample = rs.choice(len(rows), N, replace=False)


def augment(img, level, r):
    img = img.convert("RGB")
    w, h = img.size
    s = r.uniform(0.7, 0.95)  # cắt ngẫu nhiên, giữ phần lớn sản phẩm
    cw, ch = int(w * s), int(h * s)
    x, y = r.randint(0, w - cw + 1), r.randint(0, h - ch + 1)
    img = img.crop((x, y, x + cw, y + ch)).resize((w, h))
    img = ImageEnhance.Brightness(img).enhance(r.uniform(0.75, 1.25))
    img = ImageEnhance.Color(img).enhance(r.uniform(0.7, 1.3))
    if level == "manh":
        img = img.rotate(r.uniform(-20, 20), expand=True, fillcolor=(255, 255, 255))
        img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.5, 1.5)))
        bg = Image.new("RGB", (int(img.width * 1.4), int(img.height * 1.4)),
                       tuple(int(c) for c in r.randint(60, 230, 3)))  # nền màu như mặt bàn, sàn nhà
        sc = r.uniform(0.6, 0.9)
        small = img.resize((int(img.width * sc * 1.4), int(img.height * sc * 1.4)))
        bg.paste(small, (r.randint(0, bg.width - small.width + 1), r.randint(0, bg.height - small.height + 1)))
        img = bg
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(r.randint(55, 85))); buf.seek(0)
    return Image.open(buf).convert("RGB")


def encode(levels):
    import open_clip, torch, torch.nn.functional as F
    torch.set_num_threads(os.cpu_count())
    model, _, pre = open_clip.create_model_and_transforms("xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
    model.eval()
    out = {}
    for lv in levels:
        r = np.random.RandomState(7)
        vecs = []
        for b in range(0, N, 64):
            ims = [augment(Image.open(os.path.join(ROOT, "data", "images", rows[i]["image_file"])), lv, r)
                   for i in sample[b:b + 64]]
            with torch.inference_mode():
                v = F.normalize(model.encode_image(torch.stack([pre(x) for x in ims])), dim=-1)
            vecs.append(v.numpy().astype(np.float32))
            print(f"\r  {lv}: {min(b + 64, N)}/{N}", end="", flush=True)
        print()
        out[lv] = np.concatenate(vecs)
    return out


leaf_of = np.array([kg.leaf(i) for i in range(len(rows))], dtype=object)
top_of = np.array([kg.top(i) for i in range(len(rows))], dtype=object)
dup_sim = E[sample] @ E.T   # gần trùng tính trên ảnh gốc trong kho


CASES = ("co_trong_kho", "sp_moi", "danh_muc_moi", "nganh_moi")
FEATS = ("top1", "z", "gap12", "thuan_la", "thuan_nganh")


def features(s, k=50):
    """Đặc trưng từ vector cos của một truy vấn tới cả kho (giống recommender.novelty_features)."""
    top = np.argpartition(-s, k)[:k]
    top = top[np.argsort(-s[top])]
    v = s[top]
    tail = v[9:]  # láng giềng hạng 10-50 làm "nền"
    leaves = leaf_of[top[:10]]; tops = top_of[top[:10]]
    _, cl = np.unique(leaves, return_counts=True); _, ct = np.unique(tops, return_counts=True)
    return (v[0], (v[0] - tail.mean()) / (tail.std() + 1e-6), v[0] - v[1], cl.max() / 10, ct.max() / 10)


def scores(Q):
    """Đặc trưng theo từng tình huống; trả {tình huống: mảng N x len(FEATS)}."""
    S = Q @ E.T
    out = {k: np.empty((N, len(FEATS)), np.float32) for k in CASES}
    n_dup = []
    for q, i in enumerate(sample):
        s = S[q].copy()
        out["co_trong_kho"][q] = features(s)
        dup = dup_sim[q] > DUP_COS; dup[i] = True
        n_dup.append(int(dup.sum()) - 1)
        s[dup] = -1; out["sp_moi"][q] = features(s)
        s[leaf_of == leaf_of[i]] = -1; out["danh_muc_moi"][q] = features(s)
        s[top_of == top_of[i]] = -1; out["nganh_moi"][q] = features(s)
    return out, n_dup


def auroc(pos, neg):
    return round(float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])), 3)


def lr_cv(sc, neg_key):
    """Hồi quy logistic trên cả 5 đặc trưng, AUROC theo 5-fold (chia theo sản phẩm, không rò rỉ)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    pos, neg = sc["co_trong_kho"], sc[neg_key]
    pred_p, pred_n = np.empty(N), np.empty(N)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(pos):
        m = LogisticRegression(max_iter=1000).fit(np.r_[pos[tr], neg[tr]], np.r_[np.ones(len(tr)), np.zeros(len(tr))])
        pred_p[te], pred_n[te] = m.predict_proba(pos[te])[:, 1], m.predict_proba(neg[te])[:, 1]
    return auroc(pred_p, pred_n)


def summarize(sc):
    pos = sc["co_trong_kho"][:, 0]
    res = {"phan_vi_top1": {k: {p: round(float(np.percentile(v[:, 0], p)), 3) for p in (5, 25, 50, 75, 95)} for k, v in sc.items()}}
    # ngưỡng top-1 sao cho chỉ 5% / 10% ảnh "có trong kho" bị báo nhầm là lạ
    for fpr in (5, 10):
        t = float(np.percentile(pos, fpr))
        res[f"top1_nguong_bao_nham_{fpr}%"] = {"nguong": round(t, 3), **{f"bat_duoc_{k}": round(100 * float((v[:, 0] < t).mean()), 1)
                                                                           for k, v in sc.items() if k != "co_trong_kho"}}
    res["AUROC_vs_co_trong_kho"] = {
        k: {**{f: auroc(sc["co_trong_kho"][:, j], v[:, j]) for j, f in enumerate(FEATS)}, "logistic_5fold": lr_cv(sc, k)}
        for k, v in sc.items() if k != "co_trong_kho"}
    return res


report = {"N": N, "dup_cos": DUP_COS}
raw, n_dup = scores(E[sample])
report["anh_goc_tham_khao"] = summarize(raw)  # chính ảnh trong kho: co_trong_kho luôn = 1.0, chỉ để tham khảo
report["so_ban_gan_trung"] = {"trung_binh": round(float(np.mean(n_dup)), 2), "ti_le_co_it_nhat_1": round(100 * float(np.mean(np.array(n_dup) > 0)), 1)}
cache = os.path.join(ROOT, "data", "cache", f"novelty_aug_n{N}.npz")
if os.path.exists(cache):
    aug = dict(np.load(cache))
else:
    aug = encode(["nhe", "manh"]); np.savez(cache, **aug)
for lv, Q in aug.items():
    sc, _ = scores(Q)
    report[f"anh_bien_doi_{lv}"] = summarize(sc)
    np.savez(os.path.join(ROOT, "data", "cache", f"novelty_scores_{lv}_n{N}.npz"), **sc)

print(json.dumps(report, ensure_ascii=False, indent=1))
json.dump(report, open(os.path.join(ROOT, "reports", "phase9_novelty.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
