# -*- coding: utf-8 -*-
"""Fine-tune bước 3: huấn luyện nhánh chữ LAION XLM-R, nhánh ảnh khoá (vector ảnh lấy từ img_all.npy).

    python -X utf8 scripts/ft_train.py --name inbatch_l4 --neg inbatch --train_layers 4
    python -X utf8 scripts/ft_train.py --name kg_l4      --neg kg      --train_layers 4
    python -X utf8 scripts/ft_train.py --name gallery_l4 --neg gallery --train_layers 4
    python -X utf8 scripts/ft_train.py --name head       --neg inbatch --train_layers 0   # chỉ proj

--neg
  inbatch : InfoNCE đối xứng trên lô ngẫu nhiên (LiT chuẩn)
  kg      : như inbatch nhưng --kg_frac lô được dựng từ vài DANH MỤC LÁ của KG (mỗi lá --kg_per sp)
            -> negative trong lô là sản phẩm cùng loại (hard negative)
  gallery : chữ->ảnh softmax trên TOÀN BỘ ảnh train (50k, cố định vì nhánh ảnh khoá) + ảnh->chữ trong lô
--noacc_p : xác suất thay tên bằng bản bỏ dấu (augmentation cho người gõ không dấu)

Ra: data/finetune/runs/<name>/{best.pt, log.json}. best.pt chỉ chứa tham số được train.
Chọn checkpoint theo R@1 chữ->ảnh trên tập VAL (gallery = 2,000 ảnh val), trung bình bản có dấu và bỏ dấu.
"""
import argparse, json, math, os, sys, time

import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_common import FT_DIR, HiddenCache, N_LAYERS, ROOT, leaf_of, load_model, load_rows, run_top

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--neg", choices=["inbatch", "kg", "gallery"], default="inbatch")
ap.add_argument("--train_layers", type=int, default=4)
ap.add_argument("--cache_start", type=int, default=8)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--lr_proj", type=float, default=1e-4)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--noacc_p", type=float, default=0.3)
ap.add_argument("--kg_frac", type=float, default=0.5)
ap.add_argument("--kg_per", type=int, default=8)
ap.add_argument("--eval_every", type=int, default=150)
ap.add_argument("--max_steps", type=int, default=0, help=">0: dừng sớm (smoke test)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed); rs = np.random.RandomState(args.seed)
torch.set_num_threads(os.cpu_count())
assert 0 <= args.train_layers <= N_LAYERS - args.cache_start
out_dir = os.path.join(FT_DIR, "runs", args.name); os.makedirs(out_dir, exist_ok=True)

rows = load_rows()
split = json.load(open(os.path.join(FT_DIR, "split.json")))
train, val = np.array(split["train"]), np.array(split["val"])
img = torch.from_numpy(np.load(os.path.join(ROOT, "data", "embeddings", "laion_xlmr", "img_all.npy")))
caches = {v: HiddenCache(os.path.join(FT_DIR, f"cache_L{args.cache_start}_{v}")) for v in ("orig", "noacc")}

model, _, _ = load_model()
t = model.text
for p in model.parameters(): p.requires_grad = False
first_train = N_LAYERS - args.train_layers           # layer đầu tiên được train
train_layers = list(t.transformer.encoder.layer[first_train:])
params_l = [p for l in train_layers for p in l.parameters()]
params_p = list(t.proj.parameters())
for p in params_l + params_p: p.requires_grad = True
opt = torch.optim.AdamW([{"params": params_l, "lr": args.lr}, {"params": params_p, "lr": args.lr_proj}], weight_decay=0.0)
SCALE = model.logit_scale.exp().item()  # 100, giữ cố định như lúc pretrain
print(f"train {args.train_layers} layer + proj: {sum(p.numel() for p in params_l + params_p) / 1e6:.1f}M tham số; "
      f"neg={args.neg}; scale={SCALE:.0f}", flush=True)


def frozen_prefix(h, am):
    """Chạy các layer khoá nằm giữa cache_start và first_train (không lưu gradient)."""
    if first_train == args.cache_start: return h
    from ft_common import ext_mask
    with torch.no_grad():
        mask = ext_mask(model, am, h); x = h
        for layer in t.transformer.encoder.layer[args.cache_start:first_train]:
            x = layer(x, attention_mask=mask); x = x[0] if isinstance(x, tuple) else x
    return x


def encode(idx, variant_mask=None):
    """variant_mask[k]=True -> dùng bản bỏ dấu cho mẫu k."""
    if variant_mask is None or not variant_mask.any():
        h, am = caches["orig"].batch(idx)
    elif variant_mask.all():
        h, am = caches["noacc"].batch(idx)
    else:
        L = max(int(caches["noacc" if v else "orig"].len[i]) for i, v in zip(idx, variant_mask))
        h = torch.zeros(len(idx), L, 768); am = torch.zeros(len(idx), L, dtype=torch.long)
        for k, (i, v) in enumerate(zip(idx, variant_mask)):
            hh, aa = caches["noacc" if v else "orig"].batch([i])
            h[k, : hh.shape[1]] = hh[0]; am[k, : aa.shape[1]] = aa[0]
    return run_top(model, frozen_prefix(h, am), am, first_train)


@torch.no_grad()
def evaluate(idx):
    model.eval(); res = {}
    g = img[idx]
    for v in ("orig", "noacc"):
        order = idx[np.argsort(caches[v].len[idx])]  # gom theo độ dài cho nhanh
        z = torch.zeros(len(idx), 512); pos = {i: k for k, i in enumerate(idx)}
        for s in range(0, len(order), 256):
            b = order[s:s + 256]; zz = encode(b, np.full(len(b), v == "noacc"))
            for k, i in enumerate(b): z[pos[i]] = zz[k]
        sc = z @ g.T
        # số ảnh điểm cao hơn ảnh đúng. Phải lấy điểm đúng từ CÙNG ma trận sc (đường chéo): nếu tính riêng
        # bằng (z*g).sum thì lệch làm tròn ~1e-7 khiến ~36% câu bị tính "thua chính nó" (lỗi đã gặp).
        rank = (sc > sc.diag()[:, None]).sum(1)
        res[v] = {"R@1": float((rank < 1).float().mean() * 100), "R@5": float((rank < 5).float().mean() * 100),
                  "R@10": float((rank < 10).float().mean() * 100), "MRR": float((1 / (rank + 1).float()).mean())}
    model.train()
    return res


# ---- dựng các lô ----
leaf_groups = {}
for i in train: leaf_groups.setdefault(leaf_of(rows[i]), []).append(i)
big_leaves = [k for k, v in leaf_groups.items() if len(v) >= args.kg_per]
steps_per_epoch = len(train) // args.batch
total = args.max_steps or int(args.epochs * steps_per_epoch)


def make_batch():
    if args.neg == "kg" and rs.rand() < args.kg_frac:
        n_leaf = (args.batch + args.kg_per - 1) // args.kg_per
        out = []
        for lf in rs.choice(len(big_leaves), n_leaf, replace=False):  # các lá khác nhau -> không trùng sp
            out += list(rs.choice(leaf_groups[big_leaves[lf]], args.kg_per, replace=False))
        return np.array(out[: args.batch])
    return train[rs.choice(len(train), args.batch, replace=False)]


def lr_at(step):
    if step < args.warmup: return (step + 1) / args.warmup
    return 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, total - args.warmup)))


gallery = img[train]  # cho --neg gallery
pos_in_train = {int(i): k for k, i in enumerate(train)}
log = {"args": vars(args), "zero_shot_val": None, "evals": []}
best, best_score = None, -1
zs = evaluate(val); log["zero_shot_val"] = zs
print(f"zero-shot val: {zs}", flush=True)
best_score = (zs["orig"]["R@1"] + zs["noacc"]["R@1"]) / 2  # phải vượt zero-shot mới lưu

model.train(); t0 = time.time(); run_loss = 0
for step in range(total):
    for g, base in zip(opt.param_groups, (args.lr, args.lr_proj)): g["lr"] = base * lr_at(step)
    idx = make_batch()
    vm = rs.rand(len(idx)) < args.noacc_p
    z = encode(idx, vm)
    tgt = torch.arange(len(idx))
    if args.neg == "gallery":
        lt = z @ gallery.T * SCALE
        loss = (F.cross_entropy(lt, torch.tensor([pos_in_train[int(i)] for i in idx]))
                + F.cross_entropy((img[idx] @ z.T) * SCALE, tgt)) / 2
    else:
        lg = z @ img[idx].T * SCALE
        # sản phẩm trùng danh mục không phải "đúng", nhưng ảnh trùng hệt nhau (cùng nhóm) thì có thể: bỏ qua, đã chia theo nhóm
        loss = (F.cross_entropy(lg, tgt) + F.cross_entropy(lg.T, tgt)) / 2
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(params_l + params_p, 1.0); opt.step()
    run_loss += loss.item()
    if (step + 1) % 25 == 0:
        el = time.time() - t0
        print(f"bước {step + 1}/{total} loss {run_loss / 25:.3f} | {el / (step + 1):.2f}s/bước, còn {el / (step + 1) * (total - step - 1) / 60:.0f} phút", flush=True)
        run_loss = 0
    if (step + 1) % args.eval_every == 0 or step + 1 == total:
        r = evaluate(val); score = (r["orig"]["R@1"] + r["noacc"]["R@1"]) / 2
        log["evals"].append({"step": step + 1, "val": r, "score": score, "min": (time.time() - t0) / 60})
        tag = ""
        if score > best_score:
            best_score = score; tag = " *lưu*"
            torch.save({"first_train": first_train, "state": {k: v for k, v in t.state_dict().items()
                        if k.startswith("proj") or any(k.startswith(f"transformer.encoder.layer.{j}.") for j in range(first_train, N_LAYERS))},
                        "step": step + 1, "args": vars(args)}, os.path.join(out_dir, "best.pt"))
        print(f"  [val bước {step + 1}] có dấu R@1 {r['orig']['R@1']:.2f} | bỏ dấu R@1 {r['noacc']['R@1']:.2f}{tag}", flush=True)
        json.dump(log, open(os.path.join(out_dir, "log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log["best_score"] = best_score; log["train_min"] = (time.time() - t0) / 60
json.dump(log, open(os.path.join(out_dir, "log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"XONG {log['train_min']:.1f} phút; val tốt nhất (TB có dấu/bỏ dấu R@1) {best_score:.2f}", flush=True)
