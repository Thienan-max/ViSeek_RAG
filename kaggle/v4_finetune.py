# -*- coding: utf-8 -*-
"""v4 bước 2: fine-tune nhánh chữ kiểu LiT, CÙNG MỘT công thức cho LAION XLM-R và SigLIP 2.

Công thức = cấu hình gallery_l4 của v3 (scripts/ft_train.py), không chỉnh riêng cho mô hình nào:
  - khoá nhánh ảnh (dùng sẵn img.npy từ v4_encode.py), train 4 block cuối của nhánh chữ + lớp chiếu
      LAION  : text.transformer.encoder.layer[8:12] + text.proj                (29.2M tham số)
      SigLIP2: text.transformer.resblocks[8:12] + text.ln_final + text.text_projection (28.9M)
  - loss: chữ->ảnh softmax trên TOÀN BỘ ảnh train (50,031) + ảnh->chữ trong lô; nhiệt độ cố định = logit_scale
    của chính mô hình (LAION 100, SigLIP2 112.9; softmax không phụ thuộc logit_bias nên bias bỏ qua)
  - 2 epoch, lô 128, AdamW lr 2e-5 (block) / 1e-4 (lớp chiếu), warmup 100 + cosine, clip grad 1.0,
    30% tên được thay bằng bản bỏ dấu
  - đánh giá val mỗi 150 bước; giữ checkpoint có TB R@1 (có dấu, bỏ dấu) cao nhất trên val, phải vượt zero-shot
Khác v3 duy nhất: chạy nguyên nhánh chữ trên GPU (v3 cache hidden state layer 8 để chạy CPU) -> chạy lại LAION
bằng script này để kiểm tra tương đương, và chạy nhiều seed.

    python v4_finetune.py --data <dir có tiki_final.jsonl, split.json> --emb <dir có laion/img.npy, siglip2/img.npy> \
        --out <dir ra> [--models laion siglip2] [--seeds 0 1 2] [--max_steps 20]
Ra: <out>/<model>_s<seed>/{txt_orig.npy, txt_noacc.npy, idx.npy (val+test), log.json, top.pt (fp16, phần được train)}
"""
import argparse, json, math, os, sys, time, unicodedata

import numpy as np, torch, torch.nn.functional as F

OPEN_CLIP = {"laion": ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"),
             "siglip2": ("ViT-B-16-SigLIP2-256", "webli")}


def log(m): print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def strip_accents(s):  # giống hệt scripts/bm25.py và v4_encode.py (có viết thường)
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def trainable(key, model, k):
    t = model.text
    if key == "laion":
        blocks, head = list(t.transformer.encoder.layer[-k:]) if k else [], [t.proj]
    else:
        blocks, head = (list(t.transformer.resblocks[-k:]) if k else []) + [t.ln_final], [t.text_projection]
    return [p for b in blocks for p in b.parameters()], [p for h in head for p in h.parameters()], blocks + head


def run(key, seed, rows, split, args, dev):
    import open_clip
    out = os.path.join(args.out, f"{key}_s{seed}")
    if os.path.exists(os.path.join(out, "txt_noacc.npy")):
        log(f"[{key} s{seed}] đã có, bỏ qua"); return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    arch, pre = OPEN_CLIP[key]
    model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pre)
    model = model.to(dev).eval(); tok = open_clip.get_tokenizer(arch)
    del model.visual  # nhánh ảnh khoá, đã có img.npy
    if dev.type == "cuda": torch.cuda.empty_cache()
    SCALE = model.logit_scale.exp().item()

    N = len(rows)
    t0 = time.time()
    ids = {v: tok([r["name"] if v == "orig" else strip_accents(r["name"]) for r in rows]) for v in ("orig", "noacc")}
    log(f"[{key} s{seed}] tokenize 2×{N:,} tên ({time.time() - t0:.0f}s), độ dài {ids['orig'].shape[1]}")
    img = torch.from_numpy(np.load(os.path.join(args.emb, key, "img.npy"))).float().to(dev)
    assert img.shape[0] == N
    train, val, test = (np.array(split[k]) for k in ("train", "val", "test"))

    for p in model.parameters(): p.requires_grad = False
    p_blk, p_head, mods = trainable(key, model, args.train_layers)
    for p in p_blk + p_head: p.requires_grad = True
    n_train = sum(p.numel() for p in p_blk + p_head)
    opt = torch.optim.AdamW([{"params": p_blk, "lr": args.lr}, {"params": p_head, "lr": args.lr_proj}], weight_decay=0.0)

    def enc(idx, noacc_mask):
        x = torch.where(torch.from_numpy(noacc_mask)[:, None], ids["noacc"][idx], ids["orig"][idx]).to(dev)
        return F.normalize(model.encode_text(x).float(), dim=-1)

    @torch.no_grad()
    def encode_set(idx, v, bs=512):
        model.eval()
        z = torch.cat([enc(idx[s:s + bs], np.full(len(idx[s:s + bs]), v == "noacc")) for s in range(0, len(idx), bs)])
        return z

    def evaluate():
        res = {}
        g = img[val]
        for v in ("orig", "noacc"):
            sc = encode_set(val, v) @ g.T
            rank = (sc > sc.diag()[:, None]).sum(1)
            res[v] = {"R@1": float((rank < 1).float().mean() * 100), "R@10": float((rank < 10).float().mean() * 100)}
        return res

    # kiểm tra đường mã hoá: vector zero-shot phải trùng txt_orig.npy của v4_encode.py
    cos = min(float((encode_set(val[:256], v).cpu().numpy()
                     * np.load(os.path.join(args.emb, key, f"txt_{v}.npy"), mmap_mode="r")[val[:256]]).sum(1).min())
              for v in ("orig", "noacc"))
    assert cos > 0.999, f"vector zero-shot lệch v4_encode (cos min {cos})"
    zs = evaluate(); best = (zs["orig"]["R@1"] + zs["noacc"]["R@1"]) / 2
    log(f"[{key} s{seed}] train {n_train / 1e6:.1f}M tham số, scale {SCALE:.1f} | cos vs v4_encode {cos:.6f} | "
        f"zero-shot val R@1 {zs['orig']['R@1']:.2f} / bỏ dấu {zs['noacc']['R@1']:.2f}")

    total = args.max_steps or int(args.epochs * (len(train) // args.batch))
    lr_at = lambda s: (s + 1) / args.warmup if s < args.warmup else 0.5 * (1 + math.cos(math.pi * (s - args.warmup) / max(1, total - args.warmup)))
    gallery = img[train]; pos_in_train = np.full(N, -1); pos_in_train[train] = np.arange(len(train))
    L = {"model": key, "seed": seed, "args": vars(args), "trainable_params": n_train, "scale": SCALE,
         "zero_shot_val": zs, "evals": [], "cos_vs_encode": float(cos)}
    best_state, best_step = None, 0
    t0 = time.time(); run_loss = 0
    for step in range(total):
        model.train()
        for g, base in zip(opt.param_groups, (args.lr, args.lr_proj)): g["lr"] = base * lr_at(step)
        idx = train[rs.choice(len(train), args.batch, replace=False)]
        vm = rs.rand(len(idx)) < args.noacc_p
        z = enc(idx, vm)
        loss = (F.cross_entropy(z @ gallery.T * SCALE, torch.from_numpy(pos_in_train[idx]).to(dev))
                + F.cross_entropy(img[idx] @ z.T * SCALE, torch.arange(len(idx), device=dev))) / 2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(p_blk + p_head, 1.0); opt.step()
        run_loss += loss.item()
        if (step + 1) % 50 == 0:
            el = time.time() - t0
            log(f"  bước {step + 1}/{total} loss {run_loss / 50:.3f} | {el / (step + 1):.2f}s/bước, còn {el / (step + 1) * (total - step - 1) / 60:.1f} phút")
            run_loss = 0
        if (step + 1) % args.eval_every == 0 or step + 1 == total:
            r = evaluate(); score = (r["orig"]["R@1"] + r["noacc"]["R@1"]) / 2
            L["evals"].append({"step": step + 1, "val": r, "score": score})
            tag = ""
            if score > best:
                best, best_step, tag = score, step + 1, " *giữ*"
                best_state = {f"{i}": {k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for i, m in enumerate(mods)}
            log(f"  [val {step + 1}] R@1 có dấu {r['orig']['R@1']:.2f} | bỏ dấu {r['noacc']['R@1']:.2f}{tag}")
    L["train_min"] = (time.time() - t0) / 60; L["best_step"] = best_step; L["best_val_score"] = best
    if best_state is None:
        log(f"[{key} s{seed}] KHÔNG vượt zero-shot trên val -> xuất vector zero-shot")
        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pre); model = model.to(dev).eval()
    else:
        for i, m in enumerate(mods): m.load_state_dict(best_state[f"{i}"])
        torch.save({"model": key, "train_layers": args.train_layers, "step": best_step,
                    "state": {i: {k: v.half() for k, v in s.items()} for i, s in best_state.items()}}, os.path.join(out, "top.pt"))
    ev = np.array(sorted(np.concatenate([val, test])))
    for v in ("orig", "noacc"):
        np.save(os.path.join(out, f"txt_{v}.npy"), encode_set(ev, v).cpu().numpy())
    np.save(os.path.join(out, "idx.npy"), ev)
    L["final_val"] = evaluate() if best_state is not None else zs
    json.dump(L, open(os.path.join(out, "log.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"[{key} s{seed}] XONG {L['train_min']:.1f} phút, bước tốt nhất {best_step}, val R@1 {L['final_val']['orig']['R@1']:.2f} / "
        f"bỏ dấu {L['final_val']['noacc']['R@1']:.2f}")
    del model, opt, img, gallery
    if dev.type == "cuda": torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["laion", "siglip2"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train_layers", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--lr_proj", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--noacc_p", type=float, default=0.3)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--max_steps", type=int, default=0, help=">0: dừng sớm (smoke test)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"thiết bị {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} | torch {torch.__version__}")
    rows = [json.loads(l) for l in open(os.path.join(args.data, "tiki_final.jsonl"), encoding="utf-8") if l.strip()]
    split = json.load(open(os.path.join(args.data, "split.json")))
    for seed in args.seeds:          # xen kẽ mô hình theo seed: hết giờ giữa chừng vẫn có cặp so sánh
        for key in args.models:
            run(key, seed, rows, split, args, dev)
    log("HẾT")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
