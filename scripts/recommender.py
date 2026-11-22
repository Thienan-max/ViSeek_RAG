# -*- coding: utf-8 -*-
"""Gợi ý mua hàng từ text và/hoặc ảnh người dùng: FAISS + KG + câu giải thích theo mẫu cố định.
Không dùng API ngoài, không dịch.

    python scripts/recommender.py --text "giày boots nam da bò" -k 5
    python scripts/recommender.py --image anh.jpg -k 5
    python scripts/recommender.py --text "ốp lưng iphone 15" --image anh.jpg
"""
import argparse, base64, io, json, os, sys, threading

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg as kgmod
from bm25 import BM25Index
from query_parse import model_codes, parse_specs, specs_match

ROOT = kgmod.DATA_ROOT  # dữ liệu chỉ đọc; xem VISEEK_DATA_ROOT trong kg.py
# Tham số theo reports/phase4_tuning.json. Hợp nhất cả hai chỉ mục tốt hơn dùng một. lam=2, mu=1 là mức vừa phải:
# lam=4 cho điểm cao hơn ~1.6 điểm nhưng dễ dồn mọi kết quả vào một danh mục khi truy vấn mơ hồ.
DEFAULT_WEIGHTS = {"t2i": 1.0, "t2t": 1.0, "i2i": 1.0, "i2t": 1.0, "c2i": 1.0, "c2t": 1.0, "bm25": "auto"}  # bm25 thích ứng, xem bm25_auto_weight và reports/phase6_hybrid*.json
DEFAULT_LAMBDA, DEFAULT_MU = 2.0, 1.0
DEFAULT_PROTECT = 3   # giữ nguyên 3 kết quả đầu: KG không được đẩy sản phẩm gần nhất xuống (xem phase4_report.md)
DEFAULT_COMPOSE = 1.0
DEFAULT_CONFLICT_CONF = 0.7   # ngưỡng "chắc chắn về ngành"; chọn theo reports/phase5_mismatch_rule.json (từ chối nhầm <5%)
RRF_K0 = 60
# Ảnh lạ: cos ảnh-ảnh cao nhất < ngưỡng thì báo "kho có thể chưa có". 0.72 = phân vị 5% của ảnh (biến đổi nhẹ)
# của sản phẩm CÓ trong kho, tức ~5% báo nhầm. Chỉ là gợi ý mềm: ảnh chụp xấu cũng cho điểm thấp (reports/phase9_report.md).
NOVELTY_T = 0.72
EXACT_IMG_COS = 0.95  # gần trùng ảnh (cùng ngưỡng "bản gần trùng" trong eval_novelty.py)
CODE_MAX_DF = 100   # mã model xuất hiện ở >100 sản phẩm thì không còn là mã riêng (vd "x10"), bỏ qua


BM25_W_BASE, BM25_W_LEXICAL = 2.0, 6.0


def bm25_auto_weight(text):
    """Truy vấn có chữ số (mã model, dung lượng, đời máy) cần khớp từ khoá chính xác -> trọng số cao.
    Truy vấn thuần ngôn ngữ dễ bị cụm từ chức năng ("dành cho người mới bắt đầu") lấn át -> trọng số nhẹ hơn."""
    return BM25_W_LEXICAL if text and any(c.isdigit() for c in text) else BM25_W_BASE


def _load_index(path):
    return faiss.deserialize_index(np.frombuffer(open(path, "rb").read(), dtype=np.uint8))


def vnd(x):
    return f"{int(x):,}".replace(",", ".") + "₫" if x else "chưa có giá"


def product_url(r):
    """Link Tiki; sản phẩm người dùng đề xuất chưa có link (None)."""
    return None if r.get("user_added") else "https://tiki.vn/" + r["url_path"]


# Prompt cho bộ lọc "có phải ảnh sản phẩm không" (zero-shot bằng chính CLIP). Chỉ dùng để GẮN NHÃN cho người duyệt.
PHOTO_PROMPTS_PRODUCT = ["a product photo for an online shop", "a photo of an item for sale on a white background",
                         "a book cover", "a photo of clothes or shoes for sale", "a photo of an electronic device",
                         "a photo of cosmetics or a bottle", "a photo of a toy", "a photo of household goods"]
# p_product < 0.5: chặn đề xuất + báo "không phải ảnh sản phẩm". Đo: 0.4% ảnh Tiki (2,000 ảnh) bị gắn nhầm;
# 5/5 ảnh rác mẫu (chụp màn hình, nhiễu, màu trơn, hoá đơn, gradient) bị bắt (reports/phase10_report.md).
PHOTO_T = 0.5
PHOTO_PROMPTS_JUNK = ["a meme with text", "a screenshot of a website or app", "a selfie of a person's face",
                      "a photo of a landscape", "a photo of a pet animal", "random noise", "a plain blank image",
                      "a photo of a document or receipt"]
JUNK_VI = dict(zip(PHOTO_PROMPTS_JUNK, ["ảnh chế có chữ (meme)", "ảnh chụp màn hình", "ảnh chân dung", "ảnh phong cảnh",
                                        "ảnh thú cưng", "ảnh nhiễu", "ảnh trống/màu trơn", "ảnh giấy tờ, hoá đơn"]))


# ---- các model chữ (nhánh ảnh và index ảnh dùng chung) ----
# Fine-tune kiểu LiT: chỉ 4 layer cuối XLM-R + proj khác nhau giữa các model (reports/ft_report.md).
# Thứ tự = thứ tự hiển thị trên giao diện. "run" = thư mục trong data/finetune/runs/ (None = model gốc).
# "space": không gian vector. Model "siglip2" có index ảnh + chữ riêng (768 chiều) và CHỈ dùng cho truy vấn chữ:
# tìm bằng ảnh, kiểm tra ảnh lạ / ảnh rác / ảnh-chữ mâu thuẫn đều chỉnh ngưỡng trên LAION nên vẫn chạy bằng LAION.
TEXT_MODELS = {
    "siglip2_ft": {"label": "SigLIP 2 · FT", "run": "siglip2_s0", "space": "siglip2",
                   "desc": "SigLIP 2 ViT-B/16 fine-tune kiểu LiT (4 block cuối nhánh chữ), negative = toàn bộ 50k ảnh "
                           "train, seed 0. Chỉ dùng cho tìm bằng chữ; tìm bằng ảnh dùng LAION Fine-tune"},
    "ft": {"label": "LAION · FT", "run": "gallery_l4",
           "desc": "Fine-tune 4 layer cuối nhánh chữ trên 50k sản phẩm Tiki, negative = toàn bộ 50k ảnh train"},
    "ft_kg": {"label": "LAION · FT + KG", "run": "kg_l4",
              "desc": "Fine-tune như trên nhưng negative trong lô, nửa số lô dựng theo danh mục lá của KG (hard negative)"},
    "goc": {"label": "LAION · Gốc", "run": None,
            "desc": "LAION XLM-R ViT-B/32 zero-shot, chưa fine-tune"},
}
# Mặc định SigLIP 2 · FT: toàn pipeline tên SP test hit@1 95.5 so với 89.0 (LAION · FT), danh mục P@10 56.7 so với 55.4
# (reports/app_models_siglip2_ft_ft.json). Thiếu file SigLIP 2 thì tự về model LAION đầu tiên.
DEFAULT_TEXT_MODEL = os.environ.get("VISEEK_TEXT_MODEL", "siglip2_ft")  # biến môi trường để chạy lại các script đánh giá theo model
FT_START = 8   # layer đầu tiên được fine-tune (0-index); 0..7 dùng chung


def space_of(m):
    return TEXT_MODELS[m].get("space", "laion")


# index + checkpoint SigLIP 2 nằm trong thư mục dự án (kgmod.ROOT), không phải VISEEK_DATA_ROOT:
# dựng bằng scripts/v4_build_siglip2_index.py
SIGLIP_STORE = os.path.join(kgmod.ROOT, "vector_store")


def txt_index_path(store, run, space="laion"):
    if space == "siglip2":
        return os.path.join(SIGLIP_STORE, f"siglip2_txt_flat_{run.split('_')[1]}.index")
    return os.path.join(store, "laion_xlmr_txt_flat.index" if run is None else f"laion_xlmr_txt_flat_{run}.index")


def model_files_ok(store, m):
    run, sp = TEXT_MODELS[m]["run"], space_of(m)
    ok = os.path.exists(txt_index_path(store, run, sp))
    if sp == "siglip2":
        ok = ok and os.path.exists(os.path.join(SIGLIP_STORE, "siglip2_img_flat.index")) and \
             os.path.exists(os.path.join(kgmod.ROOT, "data", "v4", "ft", run, "top.pt"))
    return ok


class Recommender:
    """Chỉ mục = dữ liệu gốc (không bao giờ sửa) + lớp phủ data/user_added/ (sản phẩm người dùng đề xuất, đã duyệt).
    Mọi truy vấn và việc hoán đổi lớp phủ đi qua self.lock nên app nhiều luồng không thấy trạng thái nửa vời.
    Có nhiều model chữ (TEXT_MODELS); mỗi model có index chữ riêng, index ảnh dùng chung."""

    def __init__(self, root=ROOT, load_model=True, text_models=None):
        self.root = root
        base_kg = kgmod.load(root)
        self._base_rows, self._cats = base_kg.rows, kgmod.load_categories(root)
        store = os.path.join(root, "vector_store")
        self._base_img = _load_index(os.path.join(store, "laion_xlmr_img_flat.index"))
        names = list(text_models or TEXT_MODELS)
        # model nào thiếu index/checkpoint thì bỏ qua (vd máy chưa chạy fine-tune) thay vì sập
        self.text_models = [m for m in names if model_files_ok(store, m)]
        assert any(space_of(m) == "laion" for m in self.text_models), "cần ít nhất một model LAION (tìm bằng ảnh)"
        self.default_model = DEFAULT_TEXT_MODEL if DEFAULT_TEXT_MODEL in self.text_models else \
            next(m for m in self.text_models if space_of(m) == "laion")
        # model LAION dùng khi truy vấn có ảnh mà model đang chọn thuộc không gian khác
        self.image_model = self.default_model if space_of(self.default_model) == "laion" else \
            next(m for m in self.text_models if space_of(m) == "laion")
        self._base_txt = {m: _load_index(txt_index_path(store, TEXT_MODELS[m]["run"], space_of(m))) for m in self.text_models}
        self._base_img_by = {"laion": self._base_img}
        if any(space_of(m) == "siglip2" for m in self.text_models):
            self._base_img_by["siglip2"] = _load_index(os.path.join(SIGLIP_STORE, "siglip2_img_flat.index"))
        for m, ix in self._base_txt.items():
            assert self._base_img_by[space_of(m)].ntotal == len(self._base_rows) == ix.ntotal, \
                f"index ({m}) và metadata không khớp"
        self.overlay_dir = os.path.join(root, "data", "user_added")
        self.lock = threading.RLock()
        self._overlay_sig = None
        self.model = None
        if load_model:
            self._load_model()  # nạp trước lớp phủ: lớp phủ cần mã hoá lại tên theo từng model chữ
        self.sync_overlay(force=True, base_kg=base_kg)

    def model_key(self, text_model):
        """Tên model hợp lệ (None/không biết -> mặc định)."""
        return text_model if text_model in self.text_models else self.default_model

    @property
    def idx_txt(self):  # tương thích code cũ: index chữ của model mặc định
        return self.idx_txt_by[self.default_model]

    # ---- lớp phủ sản phẩm người dùng đề xuất ----
    def _overlay_signature(self):
        p = os.path.join(self.overlay_dir, "products.jsonl")
        return (os.path.getmtime(p), os.path.getsize(p)) if os.path.exists(p) else None

    def _read_overlay(self):
        p = os.path.join(self.overlay_dir, "products.jsonl")
        if not os.path.exists(p):
            return [], None, None
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        n = len(rows)
        img = np.load(os.path.join(self.overlay_dir, "img.npy"))[:n]
        txt = np.load(os.path.join(self.overlay_dir, "txt.npy"))[:n]
        assert len(img) == len(txt) == n, "lớp phủ: số vector và số sản phẩm không khớp"
        from PIL import Image
        for r in rows:  # ảnh cục bộ -> data URI để app hiển thị được mà không cần mở thư mục cho web
            im = Image.open(os.path.join(self.overlay_dir, "images", r["image_file"])).convert("RGB")
            im.thumbnail((280, 280)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
            r["thumbnail_url"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return rows, img, txt

    def sync_overlay(self, force=False, base_kg=None):
        """Nạp lại lớp phủ nếu products.jsonl đổi. Dựng mọi thứ ở ngoài khoá, chỉ hoán đổi trong khoá. Trả True nếu có nạp."""
        sig = self._overlay_signature()
        if not force and sig == self._overlay_sig:
            return False
        extra, img, txt = self._read_overlay()
        idx_img, idx_txt = self._base_img, dict(self._base_txt)
        idx_img_by = dict(self._base_img_by)
        if extra:
            idx_img = faiss.clone_index(self._base_img)
            idx_img.add(np.ascontiguousarray(img, dtype=np.float32))
            idx_img_by["laion"] = idx_img
            # SigLIP 2: ảnh lớp phủ chỉ có vector LAION (app không nạp nhánh ảnh SigLIP 2) -> index ảnh SigLIP 2 giữ
            # nguyên; sản phẩm lớp phủ vẫn tìm được qua index chữ (tên).
            for m in self.text_models:
                if space_of(m) == "siglip2" and self.model is None:
                    continue  # không có model để mã hoá tên: bỏ qua lớp phủ cho model này
                # txt.npy được ghi bằng model gốc; model khác thì mã hoá lại tên (lớp phủ chỉ vài chục sản phẩm)
                vec = txt if (TEXT_MODELS[m]["run"] is None or self.model is None) else \
                    np.stack([self.encode_text(r["name"], m) for r in extra])
                idx_txt[m] = faiss.clone_index(self._base_txt[m])
                idx_txt[m].add(np.ascontiguousarray(vec, dtype=np.float32))
        rows = self._base_rows + extra
        kg = base_kg if (base_kg is not None and not extra) else kgmod.KnowledgeGraph(rows, self._cats)
        bm25 = BM25Index([r["name"] + " " + r["brand_name"] for r in rows])  # tìm theo từ khoá (mã model, thông số)
        with self.lock:
            self.kg, self.rows, self.idx_img, self.idx_txt_by, self.bm25 = kg, rows, idx_img, idx_txt, bm25
            self.idx_img_by = idx_img_by
            self.n_user_added = len(extra)
            self._overlay_sig = sig
        return True

    def _load_model(self):
        import open_clip, torch
        torch.set_num_threads(os.cpu_count())
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
        self.model.eval()
        self.tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
        self.pad = self.tok.tokenizer.pad_token_id
        # model fine-tune: bản sao riêng của layer FT_START..11 + proj, nạp trọng số từ best.pt
        import copy
        t = self.model.text
        self._heads, self._siglip = {}, {}
        for m in self.text_models:
            run = TEXT_MODELS[m]["run"]
            if space_of(m) == "siglip2":  # nhánh chữ SigLIP 2 riêng (~282M tham số, ~1,1 GB RAM)
                from v4_build_siglip2_index import SiglipText
                self._siglip[m] = SiglipText(os.path.join(kgmod.ROOT, "data", "v4", "ft", run, "top.pt"))
                continue
            if run is None:
                continue
            ck = torch.load(os.path.join(self.root, "data", "finetune", "runs", run, "best.pt"), weights_only=False)
            assert ck["first_train"] == FT_START, (run, ck["first_train"])
            layers = copy.deepcopy(t.transformer.encoder.layer[FT_START:]); proj = copy.deepcopy(t.proj)
            pre = "transformer.encoder.layer."
            ls = {f"{int(k[len(pre):].split('.')[0]) - FT_START}.{k[len(pre):].split('.', 1)[1]}": v
                  for k, v in ck["state"].items() if k.startswith(pre)}
            layers.load_state_dict(ls, strict=True)
            proj.load_state_dict({k[5:]: v for k, v in ck["state"].items() if k.startswith("proj.")}, strict=True)
            self._heads[m] = (layers.eval(), proj.eval())

    # ---- mã hoá ----
    def encode_text(self, text, text_model=None):
        """Vector chữ theo model chữ đã chọn. 8 layer đầu dùng chung; model fine-tune chỉ khác 4 layer cuối + proj."""
        import torch.nn.functional as F
        m = self.model_key(text_model)
        if m in self._siglip:
            return self._siglip[m].encode([text])[0]
        with self.torch.inference_mode():
            ids = self.tok([text])
            ids = ids[:, : int((ids != self.pad).sum(1).max())]  # bỏ đệm, kết quả không đổi
            if m not in self._heads:
                return F.normalize(self.model.encode_text(ids), dim=-1).numpy()[0].astype(np.float32)
            t = self.model.text; tr = t.transformer
            am = (ids != self.pad).long()
            h = tr.embeddings(input_ids=ids)
            mask = tr._create_attention_masks(attention_mask=am, encoder_attention_mask=None, embedding_output=h,
                                              encoder_hidden_states=None, past_key_values=None)
            mask = mask[0] if isinstance(mask, tuple) else mask
            layers, proj = self._heads[m]
            for layer in list(tr.encoder.layer[:FT_START]) + list(layers):
                h = layer(h, attention_mask=mask); h = h[0] if isinstance(h, tuple) else h
            pooled = (h * am.unsqueeze(-1)).sum(1) / am.sum(1, keepdim=True)  # = MeanPooler của open_clip
            return F.normalize(proj(pooled), dim=-1).numpy()[0].astype(np.float32)

    def encode_image(self, pil_image):
        import torch.nn.functional as F
        with self.torch.inference_mode():
            x = self.preprocess(pil_image.convert("RGB")).unsqueeze(0)
            return F.normalize(self.model.encode_image(x), dim=-1).numpy()[0].astype(np.float32)

    # ---- truy xuất ----
    def retrieve_vectors(self, text_vec=None, image_vec=None, n=50, weights=None,
                         lam=None, mu=None, exclude=(), consensus_top=20, protect=None, compose=None, text=None,
                         exact_code=True, spec_rerank=True, exact_image=True, text_model=None):
        """Hợp nhất xếp hạng (RRF) từ các cặp truy vấn-chỉ mục, rồi điều chỉnh bằng độ đồng thuận danh mục (KG).
        protect: số kết quả đầu (theo xếp hạng hợp nhất) được giữ nguyên vị trí, không để KG đẩy xuống.
        compose: khi có cả ảnh và chữ, vector truy vấn = chuẩn hoá(ảnh + compose×chữ) trong không gian chung.
        text_model: model chữ đã dùng để mã hoá text_vec (chọn index chữ tương ứng).
        Trả về danh sách [(idx, điểm)] giảm dần."""
        m = self.model_key(text_model)
        assert image_vec is None or space_of(m) == "laion", "truy vấn ảnh chỉ chạy trong không gian LAION"
        idx_txt, idx_img = self.idx_txt_by[m], self.idx_img_by[space_of(m)]
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        if w["bm25"] == "auto":  # trọng số thích ứng theo loại truy vấn
            w["bm25"] = bm25_auto_weight(text)
        lam = DEFAULT_LAMBDA if lam is None else lam
        mu = DEFAULT_MU if mu is None else mu
        protect = DEFAULT_PROTECT if protect is None else protect
        compose = DEFAULT_COMPOSE if compose is None else compose
        ex = set(exclude)
        pull = n + len(ex)
        jobs = []
        if text_vec is not None and image_vec is not None:
            c = image_vec + compose * text_vec
            c = (c / np.linalg.norm(c)).astype(np.float32)
            jobs += [("c2i", idx_img, c), ("c2t", idx_txt, c)]
        elif text_vec is not None:
            jobs += [("t2i", idx_img, text_vec), ("t2t", idx_txt, text_vec)]
        elif image_vec is not None:
            jobs += [("i2i", idx_img, image_vec), ("i2t", idx_txt, image_vec)]
        if not jobs:
            raise ValueError("cần ít nhất một trong text hoặc ảnh")
        score = {}
        for name, index, v in jobs:
            if w[name] == 0:
                continue
            _, I = index.search(np.ascontiguousarray(v[None]), pull)
            rank = 0
            for j in I[0]:
                if j in ex:
                    continue
                rank += 1
                score[j] = score.get(j, 0.0) + w[name] / (RRF_K0 + rank)
        if text and w.get("bm25", 0) > 0:  # hybrid: thêm xếp hạng theo từ khoá (BM25) vào RRF
            rank = 0
            for j, _ in self.bm25.search(text, pull):
                if j in ex:
                    continue
                rank += 1
                score[j] = score.get(j, 0.0) + w["bm25"] / (RRF_K0 + rank)
        ranked = sorted(score.items(), key=lambda kv: -kv[1])[:n]
        if lam or mu:  # độ đồng thuận danh mục trong nhóm đầu bảng
            head = ranked[:consensus_top]
            tot = sum(s for _, s in head) or 1.0
            m_leaf, m_top = {}, {}
            for j, s in head:
                m_leaf[self.kg.leaf(j)] = m_leaf.get(self.kg.leaf(j), 0.0) + s / tot
                m_top[self.kg.top(j)] = m_top.get(self.kg.top(j), 0.0) + s / tot
            kept, rest = ranked[:protect], ranked[protect:]
            rest = sorted(((j, s * (1 + lam * m_leaf.get(self.kg.leaf(j), 0.0) + mu * m_top.get(self.kg.top(j), 0.0)))
                           for j, s in rest), key=lambda kv: -kv[1])
            ranked = kept + rest
        if text and spec_rerank:  # spec_rerank="no_guard": bỏ chốt chặn danh mục (chỉ để đánh giá)
            ranked = self.rerank_specs(ranked, text, guard_top=0 if spec_rerank == "no_guard" else 10)
        if text and exact_code:
            ranked = self.promote_codes(ranked, text, n, ex)
        if exact_image and image_vec is not None and text_vec is None:
            ranked = self.promote_exact_image(ranked, image_vec, n, ex)
        return ranked

    def promote_exact_image(self, ranked, image_vec, n, ex=()):
        """Chỉ tìm bằng ảnh: kết quả ảnh->ảnh gần nhất luôn đứng hạng 1, cùng mọi bản gần trùng ảnh
        (cos >= EXACT_IMG_COS) theo độ giống giảm dần; các hạng sau giữ thứ tự hợp nhất.
        Lý do: nhánh ảnh->chữ trong RRF kéo cả nhóm về đúng loại hàng nhưng làm mất sản phẩm khớp nhất
        (ảnh biến đổi nhẹ: R@1 88.8 nếu chỉ ảnh->ảnh, 51.0 qua hợp nhất; xem reports/phase10_report.md)."""
        D, I = self.idx_img.search(np.ascontiguousarray(image_vec[None].astype(np.float32)), 10 + len(ex))
        cand = [(int(j), float(d)) for d, j in zip(D[0], I[0]) if j >= 0 and j not in ex]
        hits = cand[:1] + [(j, d) for j, d in cand[1:] if d >= EXACT_IMG_COS]
        if not hits:
            return ranked
        keep = {j for j, _ in hits}
        score = dict(ranked)
        return ([(j, score.get(j, 0.0)) for j, _ in hits] + [(j, s) for j, s in ranked if j not in keep])[:n]

    # ---- xếp lại hạng theo luật cho truy vấn có mã model / thông số ----
    def promote_codes(self, ranked, text, n, ex=()):
        """Sản phẩm chứa đúng mã model trong truy vấn được đưa lên đầu. Thứ tự: nhiều mã khớp hơn trước,
        rồi điểm BM25 của cả truy vấn (phân biệt "WH-1000XM5" với "WF-1000XM5" nhờ token "wh"), rồi thứ tự hybrid.
        Lấy cả sản phẩm khớp mã nằm ngoài nhóm ứng viên."""
        cols = []
        for c in model_codes(text):
            col = self.bm25.vocab.get(c)
            if col is None:
                continue
            docs = self.bm25.W[:, col].indices  # các sản phẩm có token này (cột ma trận thưa CSC)
            if len(docs) <= CODE_MAX_DF:
                cols.append(docs)
        if not cols:
            return ranked
        hits = {}
        for docs in cols:
            for j in docs:
                if j not in ex:
                    hits[int(j)] = hits.get(int(j), 0) + 1
        pos = {j: p for p, (j, _) in enumerate(ranked)}
        score = dict(ranked)
        cand = list(hits)
        bm = dict(zip(cand, self.bm25.score_docs(text, cand)))
        promoted = sorted(cand, key=lambda j: (-hits[j], -round(float(bm[j]), 4), pos.get(j, len(ranked))))
        rest = [(j, s) for j, s in ranked if j not in hits]
        return ([(j, score.get(j, 0.0)) for j in promoted] + rest)[:n]

    def rerank_specs(self, ranked, text, guard_top=10):
        """Truy vấn có thông số (5 lít, 128GB, 1800W...): xếp theo tầng, giữ thứ tự hybrid trong mỗi tầng:
        khớp > gần đúng (lệch <= 20%) > không ghi thông số đó > lệch xa (xem query_parse.specs_match).
        Không thêm ứng viên mới.
        Chốt chặn danh mục: chỉ đổi chỗ giữa các sản phẩm thuộc danh mục lá đã có trong top-guard_top ban đầu;
        sản phẩm danh mục khác đứng yên. Không có chốt này, "nồi chiên 5l" kéo cả bình nước 5L lên
        (P@10 cùng danh mục 66.9 -> 49.3, xem reports/phase8_rerank.json)."""
        q = parse_specs(text)
        if not q:
            return ranked
        allowed = {self.kg.leaf(j) for j, _ in ranked[:guard_top]} if guard_top else None
        slots = [p for p, (j, _) in enumerate(ranked) if allowed is None or self.kg.leaf(j) in allowed]
        movable = [ranked[p] for p in slots]
        movable.sort(key=lambda js: -specs_match(q, parse_specs(self.rows[js[0]]["name"])))  # sort ổn định
        out = list(ranked)
        for p, item in zip(slots, movable):
            out[p] = item
        return out

    # ---- kiểm tra ảnh và chữ có nói về cùng một ngành hàng không ----
    def group_distribution(self, vec, exclude=None, k=10):
        """Phân bố nhóm ngành gốc (qua KG) của top-k tìm trong chỉ mục ảnh: {id nhóm: tỉ lệ}."""
        _, I = self.idx_img.search(np.ascontiguousarray(vec[None].astype(np.float32)), k + 1)
        row = [x for x in I[0] if exclude is None or x != exclude][:k]
        d = {}
        for x in row:
            d[self.kg.top(x)] = d.get(self.kg.top(x), 0.0) + 1.0 / k
        return d

    def check_consistency(self, text_vec, image_vec, conf=None, exclude=None):
        """Mâu thuẫn chỉ khi CẢ HAI phía cùng chắc chắn (>= conf) về một nhóm ngành và hai nhóm khác nhau.
        Chữ chỉ có thuộc tính (màu, size, giá...) không chắc về ngành nào nên không bị từ chối."""
        conf = DEFAULT_CONFLICT_CONF if conf is None else conf
        di, dt = self.group_distribution(image_vec, exclude), self.group_distribution(text_vec)
        gi, si = max(di.items(), key=lambda kv: kv[1])
        gt, st = max(dt.items(), key=lambda kv: kv[1])
        return {"conflict": bool(gi != gt and si >= conf and st >= conf),
                "image_group": self.kg.cat_name.get(gi, gi), "text_group": self.kg.cat_name.get(gt, gt),
                "image_conf": round(si, 2), "text_conf": round(st, 2)}

    def photo_check(self, image_vec):
        """Xác suất (zero-shot) ảnh là ảnh sản phẩm, so với các loại ảnh rác thường gặp (meme, chụp màn hình...)."""
        if not hasattr(self, "_photo_txt"):
            # luôn dùng model GỐC: ngưỡng PHOTO_T được chỉnh trên model gốc với prompt tiếng Anh
            self._photo_txt = np.stack([self.encode_text(p, "goc") for p in PHOTO_PROMPTS_PRODUCT + PHOTO_PROMPTS_JUNK])
        logits = 100.0 * (self._photo_txt @ image_vec)  # 100 = nhiệt độ chuẩn của CLIP
        p = np.exp(logits - logits.max()); p /= p.sum()
        n = len(PHOTO_PROMPTS_PRODUCT)
        j = int(np.argmax(p[n:]))
        pp = float(p[:n].sum())
        return {"p_product": round(pp, 3), "is_product": pp >= PHOTO_T, "junk_label": PHOTO_PROMPTS_JUNK[j],
                "junk_label_vi": JUNK_VI[PHOTO_PROMPTS_JUNK[j]], "p_junk_label": round(float(p[n + j]), 3)}

    def nearest(self, image_vec, k=10):
        """[(idx, cos)] ảnh gần nhất trong kho (dùng để kiểm tra trùng và gợi ý danh mục khi đề xuất)."""
        with self.lock:
            D, I = self.idx_img.search(np.ascontiguousarray(image_vec[None].astype(np.float32)), k)
            return [(int(j), float(d)) for d, j in zip(D[0], I[0]) if j >= 0]

    def suggest_leaf(self, image_vec, k=10):
        """Danh mục lá phổ biến nhất trong k ảnh gần nhất, làm giá trị mặc định khi người dùng đề xuất."""
        cnt = {}
        for j, _ in self.nearest(image_vec, k):
            cnt[self.kg.leaf(j)] = cnt.get(self.kg.leaf(j), 0) + 1
        return max(cnt, key=cnt.get) if cnt else None

    def leaf_choices(self):
        """[(nhãn hiển thị, id lá)] cho ô chọn danh mục, sắp theo tên."""
        out = []
        for leaf, members in self.kg.by_leaf.items():
            names = self.kg.category_names(members[0])
            out.append((" > ".join(names[-2:]) if names else leaf, leaf))
        return sorted(out, key=lambda x: x[0].lower())

    def novelty(self, image_vec, exclude=None, t=None):
        """Ảnh có giống rõ rệt sản phẩm nào trong kho không (cos ảnh-ảnh cao nhất so với ngưỡng)."""
        t = NOVELTY_T if t is None else t
        D, I = self.idx_img.search(np.ascontiguousarray(image_vec[None].astype(np.float32)), 2)
        top1 = float(next(d for d, j in zip(D[0], I[0]) if j != exclude))
        return {"is_novel": top1 < t, "top1": round(top1, 3), "threshold": t}

    # ---- gợi ý + câu giải thích theo mẫu ----
    def recommend(self, text=None, image=None, k=5, check=True, text_model=None, **kw):
        kw["text_model"] = self.model_key(text_model)
        if image is not None and space_of(kw["text_model"]) != "laion":
            kw["text_model"] = self.image_model  # có ảnh: vector ảnh và chữ phải cùng không gian LAION
        res = self._recommend_outer(text, image, k, check, **kw)
        res["text_model"] = kw["text_model"]  # model thực sự dùng (giao diện hiển thị)
        return res

    def _recommend_outer(self, text, image, k, check, **kw):
        tv = self.encode_text(text, kw["text_model"]) if text and text.strip() else None   # mã hoá ở ngoài khoá (phần tốn CPU nhất)
        iv = self.encode_image(image) if image is not None else None
        if check and tv is not None and iv is not None and kw["text_model"] != "goc":
            kw["_gate_vec"] = self.encode_text(text, "goc")
        with self.lock:
            return self._recommend(text, tv, iv, k, check, **kw)

    def _recommend(self, text, tv, iv, k, check, **kw):
        image = iv  # chỉ dùng để biết có ảnh hay không
        if check and tv is not None and iv is not None:
            # Cổng kiểm tra mâu thuẫn LUÔN dùng vector chữ của model gốc (ngưỡng 0.7 chỉnh trên model gốc, GĐ 5).
            # Với model fine-tune: ở 0.7 từ chối nhầm chữ chỉ-thuộc-tính 9.5% (gốc 5.0%); nâng lên 0.8 thì bỏ lọt
            # cả ca rõ ràng (ảnh ghế + "nồi cơm điện"). Xem reports/v3_conflict_conf.json.
            gate = tv if kw["text_model"] == "goc" else kw.pop("_gate_vec")
            c = self.check_consistency(gate, iv, exclude=kw.get("exclude", [None])[0] if kw.get("exclude") else None)
            if c["conflict"]:
                return {"rejected": True, "summary": (
                    f"Ảnh và mô tả có vẻ nói về hai loại sản phẩm khác nhau: ảnh giống nhóm «{c['image_group']}», "
                    f"còn mô tả giống nhóm «{c['text_group']}». Vui lòng kiểm tra lại ảnh hoặc mô tả, "
                    "hoặc chỉ dùng một trong hai."), "items": [], "related": [], "consistency": c}
        ranked = self.retrieve_vectors(tv, iv, n=max(50, k), text=text, **kw)
        top = [j for j, _ in ranked[:k]]
        res = self.explain(top, text, image is not None)
        if iv is not None:
            res["novelty"] = self.novelty(iv)
            res["photo"] = self.photo_check(iv)
        return res

    def explain(self, top, text, has_image):
        rows, kg = self.rows, self.kg
        if not top:
            return {"summary": "Không tìm thấy sản phẩm phù hợp.", "items": [], "related": []}
        leaf_count = {}
        for j in top:
            leaf_count[kg.leaf(j)] = leaf_count.get(kg.leaf(j), 0) + 1
        dom_leaf, dom_n = max(leaf_count.items(), key=lambda kv: kv[1])
        dom_idx = next(j for j in top if kg.leaf(j) == dom_leaf)
        dom_name = kg.category_names(dom_idx)[-1] if kg.category_names(dom_idx) else "danh mục chính"

        # nhãn nổi bật, chỉ gán khi dữ liệu thực sự có
        def pick(key, ok, best):
            cand = [j for j in top if ok(rows[j])]
            return best(cand, key=lambda j: key(rows[j])) if cand else None
        cheapest = pick(lambda r: r["price"], lambda r: r["price"] > 0, min) if len(top) > 1 else None
        bestseller = pick(lambda r: r["quantity_sold"], lambda r: r["quantity_sold"] >= 50, max)  # ngưỡng 50: 14 lượt chưa đáng gọi "bán chạy"
        toprated = pick(lambda r: (r["rating_average"], r["review_count"]),
                        lambda r: r["review_count"] >= 10 and r["rating_average"] >= 4.5, max)
        labels = {}
        for tag, j in (("Phù hợp nhất", top[0]), ("Giá thấp nhất", cheapest),
                       ("Bán chạy nhất", bestseller), ("Đánh giá cao nhất", toprated)):
            if j is not None:
                labels.setdefault(j, []).append(tag)

        items = []
        for pos, j in enumerate(top, 1):
            r = rows[j]
            why = []
            if pos == 1:
                why.append("Khớp nhất với yêu cầu của bạn.")
            if kg.leaf(j) == dom_leaf and dom_n >= 2:
                why.append(f"Thuộc danh mục «{dom_name}», cùng nhóm với {dom_n}/{len(top)} kết quả.")
            if r["review_count"] >= 10 and r["rating_average"] >= 4.0:
                why.append(f"Được đánh giá {r['rating_average']:.1f}★ từ {r['review_count']:,} lượt.".replace(",", "."))
            if r["quantity_sold"] >= 10:
                why.append(f"Đã bán {r['quantity_sold']:,} sản phẩm.".replace(",", "."))
            if r["discount_rate"] and r["discount_rate"] >= 10:
                why.append(f"Đang giảm {int(r['discount_rate'])}% (giá gốc {vnd(r['original_price'])}).")
            if r.get("origin") and r["origin"] != "Việt Nam":  # "Việt Nam" quá phổ biến, không mang thông tin
                why.append(f"Xuất xứ: {r['origin']}.")
            if r.get("user_added"):
                why.append("Sản phẩm do người dùng đề xuất, đã được duyệt; chưa có trên Tiki.")
            items.append({
                "rank": pos, "idx": int(j), "id": r["id"], "name": r["name"], "price": r["price"],
                "price_text": vnd(r["price"]), "brand": r["brand_name"], "seller": r["seller_name"],
                "rating": r["rating_average"] or None, "reviews": r["review_count"], "sold": r["quantity_sold"],
                "category": kg.category_path_text(j), "url": product_url(r),
                "image_file": r["image_file"], "thumbnail": r["thumbnail_url"],
                "labels": labels.get(j, []), "reasons": why})

        q = []
        if text and text.strip():
            q.append(f"«{text.strip()}»")
        if has_image:
            q.append("ảnh bạn gửi")
        others = [kg.category_names(next(x for x in top if kg.leaf(x) == c))[-1] for c in leaf_count if c != dom_leaf]
        summary = f"Tìm thấy {len(top)} gợi ý cho {' và '.join(q)}. Nhóm chính: «{kg.category_path_text(dom_idx)}» ({dom_n}/{len(top)} kết quả)."
        if others:
            summary += " Ngoài ra còn có: " + ", ".join(f"«{o}»" for o in others[:3]) + "."
        related = [{"idx": int(x), "name": rows[x]["name"], "price_text": vnd(rows[x]["price"]), "why": why,
                    "url": product_url(rows[x]), "thumbnail": rows[x]["thumbnail_url"]}
                   for x, why in kg.related(top[0], exclude=top, limit=5)]
        return {"summary": summary, "items": items, "related": related}


def format_markdown(res):
    out = [res["summary"], ""]
    for it in res["items"]:
        tags = (" — **" + " · ".join(it["labels"]) + "**") if it["labels"] else ""
        out.append(f"{it['rank']}. **{it['name']}**{tags}")
        meta = [it["price_text"]]
        if it["brand"] and it["brand"] != "No Brand":
            meta.append(f"Thương hiệu {it['brand']}")
        if it["seller"]:
            meta.append(f"Bán bởi {it['seller']}")
        out.append("   " + " | ".join(meta))
        out += [f"   - {r}" for r in it["reasons"]]
        out.append(f"   {it['url']}")
    if res["related"]:
        out += ["", "Có thể bạn cũng quan tâm:"]
        out += [f"- {r['name']} ({r['price_text']}) — {r['why']}" for r in res["related"]]
    return "\n".join(out)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--text"); ap.add_argument("--image"); ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    if not a.text and not a.image:
        sys.exit("cần --text và/hoặc --image")
    from PIL import Image
    rec = Recommender()
    print(format_markdown(rec.recommend(a.text, Image.open(a.image) if a.image else None, k=a.k)))
