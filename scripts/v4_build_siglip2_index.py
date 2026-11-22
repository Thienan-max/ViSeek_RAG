# -*- coding: utf-8 -*-
"""Dựng chỉ mục FAISS cho model chữ SigLIP 2 + LiT (seed 0) để app dùng, và đo lại số đo test trên máy.

Vào:  data/v4/siglip2/img.npy                  ảnh 57,031 x 768 (nhánh ảnh khoá khi fine-tune nên dùng thẳng)
      data/v4/ft/siglip2_s0/top.pt             phần nhánh chữ đã fine-tune (tải từ Output notebook Kaggle)
      <dữ liệu>/data/processed/tiki_final.jsonl, <dữ liệu>/data/finetune/split.json   (VISEEK_DATA_ROOT)
Ra:   vector_store/siglip2_img_flat.index, vector_store/siglip2_txt_flat_s0.index   (thư mục dự án này)
      reports/ft/siglip2_s0.json                số đo test, cùng định dạng reports/ft/*.json (giao diện hiển thị)

    python -X utf8 scripts/v4_build_siglip2_index.py        # ~40 phút CPU (mã hoá 57k tên)
"""
import json, os, sys, time

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg as kgmod  # noqa: E402
from bm25 import strip_accents  # noqa: E402  (giống hệt bản dùng khi fine-tune)

ROOT, DATA = kgmod.ROOT, kgmod.DATA_ROOT
RUN = "siglip2_s0"
STORE = os.path.join(ROOT, "vector_store")


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def write_index(x, path):
    ix = faiss.IndexFlatIP(x.shape[1]); ix.add(np.ascontiguousarray(x, dtype=np.float32))
    with open(path, "wb") as f:  # faiss.write_index lỗi với đường dẫn Unicode
        f.write(faiss.serialize_index(ix).tobytes())


def recall(q, g, ks=(1, 5, 10)):
    """q[i] khớp g[i]; trả R@k (%) + MRR. Tính theo khối để không cần ma trận N x N trọn vẹn."""
    ranks = []
    for s in range(0, len(q), 1000):
        sc = q[s:s + 1000] @ g.T
        pos = sc[np.arange(sc.shape[0]), np.arange(s, s + sc.shape[0])]
        ranks.append((sc > pos[:, None]).sum(1))
    r = np.concatenate(ranks)
    return {**{f"R@{k}": float((r < k).mean() * 100) for k in ks}, "MRR": float((1.0 / (r + 1)).mean())}


def main():
    os.makedirs(STORE, exist_ok=True)
    rows = kgmod.load(DATA).rows
    split = json.load(open(os.path.join(DATA, "data", "finetune", "split.json"), encoding="utf-8"))
    test = np.array(split["test"])
    img = np.load(os.path.join(ROOT, "data", "v4", "siglip2", "img.npy"))
    assert img.shape == (len(rows), 768), img.shape
    write_index(img, os.path.join(STORE, "siglip2_img_flat.index"))
    log(f"index ảnh: {img.shape}")

    enc = SiglipText()
    t = time.time()
    txt = enc.encode([r["name"] for r in rows], progress=True)
    log(f"mã hoá {len(rows):,} tên: {time.time() - t:.0f}s")
    np.save(os.path.join(ROOT, "data", "v4", "ft", RUN, "txt_all_orig.npy"), txt)
    write_index(txt, os.path.join(STORE, f"siglip2_txt_flat_{RUN.split('_')[1]}.index"))

    # kiểm tra: trùng vector Kaggle xuất ra (val+test)
    ev = np.load(os.path.join(ROOT, "data", "v4", "ft", RUN, "idx.npy"))
    ref = np.load(os.path.join(ROOT, "data", "v4", "ft", RUN, "txt_orig.npy"))
    cos = (txt[ev] * ref).sum(1)
    log(f"cos với vector Kaggle (val+test {len(ev):,}): min {cos.min():.6f}")
    assert cos.min() > 0.999

    # số đo test (cùng định dạng reports/ft/*.json): bỏ dấu dùng vector Kaggle (đã kiểm cos = 1 ở trên)
    pos = {j: i for i, j in enumerate(ev)}
    ref_noacc = np.load(os.path.join(ROOT, "data", "v4", "ft", RUN, "txt_noacc.npy"))
    noacc_test = ref_noacc[[pos[j] for j in test]]
    out = {"run": RUN, "model": "ViT-B-16-SigLIP2-256 + LiT (4 block cuối nhánh chữ), seed 0",
           "step": int(json.load(open(os.path.join(ROOT, "data", "v4", "ft", RUN, "log.json"), encoding="utf-8"))["best_step"]),
           "n_test": int(len(test)),
           "t2i_test_orig": recall(txt[test], img[test]),
           "t2i_test_noacc": recall(noacc_test, img[test]),
           "i2t_test": recall(img[test], txt[test]),
           "t2i_full_orig": None, "measured_on": "CPU máy cục bộ, scripts/v4_build_siglip2_index.py"}
    # kho đầy đủ 57k: truy vấn = 5k tên test, ứng viên = toàn bộ ảnh
    sc_rank = []
    for s in range(0, len(test), 500):
        sc = txt[test[s:s + 500]] @ img.T
        p = sc[np.arange(sc.shape[0]), test[s:s + 500]]
        sc_rank.append((sc > p[:, None]).sum(1))
    r = np.concatenate(sc_rank)
    out["t2i_full_orig"] = {**{f"R@{k}": float((r < k).mean() * 100) for k in (1, 5, 10)}, "MRR": float((1.0 / (r + 1)).mean())}
    json.dump(out, open(os.path.join(ROOT, "reports", "ft", f"{RUN}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"test 5k R@1 có dấu {out['t2i_test_orig']['R@1']:.2f} | bỏ dấu {out['t2i_test_noacc']['R@1']:.2f} | "
        f"kho 57k R@1 {out['t2i_full_orig']['R@1']:.2f} R@10 {out['t2i_full_orig']['R@10']:.2f}")


class SiglipText:
    """Nhánh chữ SigLIP 2 (không nạp nhánh ảnh) + phần fine-tune trong top.pt. Dùng chung cho app (recommender)."""
    ARCH, PRE = "ViT-B-16-SigLIP2-256", "webli"

    def __init__(self, ckpt=os.path.join(ROOT, "data", "v4", "ft", RUN, "top.pt")):
        import open_clip, torch
        self.torch = torch
        model, _, _ = open_clip.create_model_and_transforms(self.ARCH, pretrained=self.PRE)
        del model.visual
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert ck["model"] == "siglip2", ck["model"]
        t = model.text  # thứ tự module giống kaggle/v4_finetune.py trainable(): k block cuối, ln_final, text_projection
        mods = list(t.transformer.resblocks[-ck["train_layers"]:]) + [t.ln_final, t.text_projection]
        for i, m in enumerate(mods):
            m.load_state_dict({k: v.float() for k, v in ck["state"][str(i)].items()}, strict=True)
        self.model = model.eval()
        self.tok = open_clip.get_tokenizer(self.ARCH)
        self.step = ck["step"]

    def encode(self, texts, bs=256, progress=False):
        import torch.nn.functional as F
        out, t0 = [], time.time()
        with self.torch.inference_mode():
            for s in range(0, len(texts), bs):
                out.append(F.normalize(self.model.encode_text(self.tok(texts[s:s + bs])).float(), dim=-1).numpy())
                if progress and (s // bs) % 20 == 0:
                    done = s + len(texts[s:s + bs])
                    log(f"  {done:,}/{len(texts):,} ({done / (time.time() - t0):.0f} câu/s)")
        return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(os.cpu_count())
    main()
