# -*- coding: utf-8 -*-
"""Gợi ý mua hàng từ text và/hoặc ảnh người dùng: FAISS + KG + câu giải thích theo mẫu cố định.
Không dùng API ngoài, không dịch.

    python scripts/recommender.py --text "giày boots nam da bò" -k 5
    python scripts/recommender.py --image anh.jpg -k 5
    python scripts/recommender.py --text "ốp lưng iphone 15" --image anh.jpg
"""
import argparse, os, sys

import faiss, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg as kgmod
from bm25 import BM25Index
from query_parse import model_codes, parse_specs, specs_match

ROOT = kgmod.ROOT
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
CODE_MAX_DF = 100   # mã model xuất hiện ở >100 sản phẩm thì không còn là mã riêng (vd "x10"), bỏ qua


BM25_W_BASE, BM25_W_LEXICAL = 2.0, 6.0


def bm25_auto_weight(text):
    """Truy vấn có chữ số (mã model, dung lượng, đời máy) cần khớp từ khoá chính xác -> trọng số cao.
    Truy vấn thuần ngôn ngữ dễ bị cụm từ chức năng ("dành cho người mới bắt đầu") lấn át -> trọng số nhẹ hơn."""
    return BM25_W_LEXICAL if text and any(c.isdigit() for c in text) else BM25_W_BASE


def _load_index(path):
    return faiss.deserialize_index(np.frombuffer(open(path, "rb").read(), dtype=np.uint8))


def vnd(x):
    return f"{int(x):,}".replace(",", ".") + "₫"


class Recommender:
    def __init__(self, root=ROOT, load_model=True):
        self.kg = kgmod.load(root)
        self.rows = self.kg.rows
        store = os.path.join(root, "vector_store")
        self.idx_img = _load_index(os.path.join(store, "laion_xlmr_img_flat.index"))
        self.idx_txt = _load_index(os.path.join(store, "laion_xlmr_txt_flat.index"))
        assert self.idx_img.ntotal == len(self.rows) == self.idx_txt.ntotal, "index và metadata không khớp"
        self.bm25 = BM25Index([r["name"] + " " + r["brand_name"] for r in self.rows])  # tìm theo từ khoá (mã model, thông số)
        self.model = None
        if load_model:
            self._load_model()

    def _load_model(self):
        import open_clip, torch
        torch.set_num_threads(os.cpu_count())
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "xlm-roberta-base-ViT-B-32", pretrained="laion5b_s13b_b90k")
        self.model.eval()
        self.tok = open_clip.get_tokenizer("xlm-roberta-base-ViT-B-32")
        self.pad = self.tok.tokenizer.pad_token_id

    # ---- mã hoá ----
    def encode_text(self, text):
        import torch.nn.functional as F
        with self.torch.inference_mode():
            ids = self.tok([text])
            ids = ids[:, : int((ids != self.pad).sum(1).max())]  # bỏ đệm, kết quả không đổi
            return F.normalize(self.model.encode_text(ids), dim=-1).numpy()[0].astype(np.float32)

    def encode_image(self, pil_image):
        import torch.nn.functional as F
        with self.torch.inference_mode():
            x = self.preprocess(pil_image.convert("RGB")).unsqueeze(0)
            return F.normalize(self.model.encode_image(x), dim=-1).numpy()[0].astype(np.float32)

    # ---- truy xuất ----
    def retrieve_vectors(self, text_vec=None, image_vec=None, n=50, weights=None,
                         lam=None, mu=None, exclude=(), consensus_top=20, protect=None, compose=None, text=None,
                         exact_code=True, spec_rerank=True):
        """Hợp nhất xếp hạng (RRF) từ các cặp truy vấn-chỉ mục, rồi điều chỉnh bằng độ đồng thuận danh mục (KG).
        protect: số kết quả đầu (theo xếp hạng hợp nhất) được giữ nguyên vị trí, không để KG đẩy xuống.
        compose: khi có cả ảnh và chữ, vector truy vấn = chuẩn hoá(ảnh + compose×chữ) trong không gian chung.
        Trả về danh sách [(idx, điểm)] giảm dần."""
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
            jobs += [("c2i", self.idx_img, c), ("c2t", self.idx_txt, c)]
        elif text_vec is not None:
            jobs += [("t2i", self.idx_img, text_vec), ("t2t", self.idx_txt, text_vec)]
        elif image_vec is not None:
            jobs += [("i2i", self.idx_img, image_vec), ("i2t", self.idx_txt, image_vec)]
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
        return ranked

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

    def novelty(self, image_vec, exclude=None, t=None):
        """Ảnh có giống rõ rệt sản phẩm nào trong kho không (cos ảnh-ảnh cao nhất so với ngưỡng)."""
        t = NOVELTY_T if t is None else t
        D, I = self.idx_img.search(np.ascontiguousarray(image_vec[None].astype(np.float32)), 2)
        top1 = float(next(d for d, j in zip(D[0], I[0]) if j != exclude))
        return {"is_novel": top1 < t, "top1": round(top1, 3), "threshold": t}

    # ---- gợi ý + câu giải thích theo mẫu ----
    def recommend(self, text=None, image=None, k=5, check=True, **kw):
        tv = self.encode_text(text) if text and text.strip() else None
        iv = self.encode_image(image) if image is not None else None
        if check and tv is not None and iv is not None:
            c = self.check_consistency(tv, iv, exclude=kw.get("exclude", [None])[0] if kw.get("exclude") else None)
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
            items.append({
                "rank": pos, "idx": int(j), "id": r["id"], "name": r["name"], "price": r["price"],
                "price_text": vnd(r["price"]), "brand": r["brand_name"], "seller": r["seller_name"],
                "rating": r["rating_average"] or None, "reviews": r["review_count"], "sold": r["quantity_sold"],
                "category": kg.category_path_text(j), "url": "https://tiki.vn/" + r["url_path"],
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
                    "url": "https://tiki.vn/" + rows[x]["url_path"], "thumbnail": rows[x]["thumbnail_url"]}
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
