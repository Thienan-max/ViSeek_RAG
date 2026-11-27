# -*- coding: utf-8 -*-
"""ViSeek: backend FastAPI. Lớp bọc mỏng quanh phần lõi có sẵn (scripts/recommender.py, advisor.py, kg.py);
không có logic tìm kiếm riêng ở đây.

    cd web/frontend && npm install && npm run build      # dựng giao diện một lần (ra web/frontend/dist)
    python -X utf8 web/server.py                          # -> http://127.0.0.1:8000

Biến môi trường: PORT (mặc định 8000), HOST (mặc định 127.0.0.1), ADVISOR_FREE (1 = cho câu tư vấn tự do; mặc định 1),
VISEEK_TEXT_MODEL (model chữ mặc định: siglip2_ft | ft | ft_kg | goc; mặc định siglip2_ft),
VISEEK_DATA_ROOT (thư mục chứa data/ và vector_store/ để đọc; mặc định là thư mục dự án).
Bản demo online: VISEEK_IMG_CDN=1 lấy ảnh từ thumbnail_url (CDN Tiki) thay vì data/images/ (không phải đưa 57k ảnh
lên máy chủ); VISEEK_UI_MODELS=siglip2_ft chỉ hiện các model này ở nút chọn (model khác vẫn chạy ngầm, vd LAION cho ảnh).
Cache lời tư vấn luôn ghi vào data/cache/ của thư mục dự án này, không ghi vào VISEEK_DATA_ROOT.

v3: chọn model chữ cho từng truy vấn (tham số `model`); danh sách + số đo ở /api/models.
"""
import io, json, os, re, sys, time

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from recommender import TEXT_MODELS, Recommender, product_url, vnd  # noqa: E402
import advisor  # noqa: E402
from kg import DATA_ROOT  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MAX_TEXT, MAX_SIDE, MAX_UPLOAD = 200, 1024, 10 * 1024 * 1024
ADVISOR_FREE = os.environ.get("ADVISOR_FREE", "1") == "1"
IMG_DIRS = [os.path.join(DATA_ROOT, "data", "images"), os.path.join(DATA_ROOT, "data", "user_added", "images")]
SAFE_FILE = re.compile(r"^[A-Za-z0-9_\-]{1,120}\.jpg$")  # chặn đường dẫn kiểu ../ khi phục vụ ảnh
DIST = os.path.join(ROOT, "web", "frontend", "dist")

print("Đang nạp model và chỉ mục...", flush=True)
REC = Recommender()
print(f"Sẵn sàng: {len(REC.rows):,} sản phẩm; model chữ: {REC.text_models} (mặc định {REC.default_model})", flush=True)
app = FastAPI(title="ViSeek API", docs_url="/api/docs", openapi_url="/api/openapi.json")


# ---- tiện ích ----
IMG_CDN = os.environ.get("VISEEK_IMG_CDN", "0") == "1"
UI_MODELS = [m for m in os.environ.get("VISEEK_UI_MODELS", "").split(",") if m.strip()]


def image_url(row):
    """Ảnh từ máy (không phụ thuộc CDN); sản phẩm người dùng đề xuất đã có sẵn data URI.
    VISEEK_IMG_CDN=1: dùng thumbnail_url của Tiki (bản online không mang theo thư mục ảnh)."""
    return row["thumbnail_url"] if (IMG_CDN or row.get("user_added")) else f"/img/{row['image_file']}"


def card(idx, extra=None):
    """Dữ liệu tối thiểu để hiển thị một thẻ sản phẩm."""
    r = REC.rows[idx]
    names = REC.kg.category_names(idx)
    return {"idx": int(idx), "name": r["name"], "price": r["price"], "price_text": vnd(r["price"]),
            "original_price": r["original_price"], "discount_rate": r["discount_rate"],
            "rating": r["rating_average"] or None, "reviews": r["review_count"], "sold": r["quantity_sold"],
            "brand": r["brand_name"] if r["brand_name"] != "No Brand" else None, "seller": r["seller_name"],
            "category": names[-1] if names else "", "image": image_url(r), "url": product_url(r),
            "user_added": bool(r.get("user_added")), **(extra or {})}


def read_image(upload):
    if upload is None:
        return None
    data = upload.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Ảnh quá lớn (tối đa 10 MB).")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Không đọc được ảnh.")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


# ---- API ----
@app.get("/api/health")
def health():
    return {"ok": True, "products": len(REC.rows), "user_added": REC.n_user_added, "llm": advisor.LLM_MODEL,
            "llm_remote": advisor.REMOTE_LLM, "advisor_free": ADVISOR_FREE, "text_models": REC.text_models, "default_model": REC.default_model}


def _test_metrics(run):
    """Số đo trên tập test fine-tune (reports/ft/<run>.json), để giao diện hiển thị khi chọn model."""
    try:
        x = json.load(open(os.path.join(ROOT, "reports", "ft", f"{run or 'zero_shot'}.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"r1": round(x["t2i_test_orig"]["R@1"], 2), "r1_noacc": round(x["t2i_test_noacc"]["R@1"], 2),
            "r10_full": round(x["t2i_full_orig"]["R@10"], 2), "n_test": x["n_test"]}


@app.get("/api/models")
def models():
    return [{"id": m, "label": TEXT_MODELS[m]["label"], "desc": TEXT_MODELS[m]["desc"], "run": TEXT_MODELS[m]["run"],
             "default": m == REC.default_model, "metrics": _test_metrics(TEXT_MODELS[m]["run"]),
             "hidden": bool(UI_MODELS) and m not in UI_MODELS} for m in REC.text_models]  # ẩn khỏi nút chọn, vẫn có nhãn


_CATS = None


@app.get("/api/categories")
def categories():
    """27 nhóm ngành gốc từ KG, mỗi nhóm kèm ảnh của sản phẩm bán chạy nhất làm đại diện."""
    global _CATS
    if _CATS is None:
        out = []
        for top, members in REC.kg.by_top.items():
            best = max(members, key=lambda j: REC.rows[j]["quantity_sold"])
            out.append({"id": top, "name": REC.kg.cat_name.get(top, top), "count": len(members),
                        "image": image_url(REC.rows[best])})
        _CATS = sorted(out, key=lambda c: -c["count"])
    return _CATS


def browse_category(cat, k):
    """Bấm ô ngành hàng: lấy thẳng sản phẩm của nhóm gốc trong KG, xếp theo lượt bán.
    Trước đây tên nhóm bị đem đi tìm như một câu ("Nhà Sách Tiki" -> ly cocktail "Tiki", thuốc chuột "Green Home")."""
    t = time.perf_counter()
    members = REC.kg.by_top.get(cat)
    if not members:
        raise HTTPException(404, "Không có nhóm ngành hàng này.")
    name = REC.kg.cat_name.get(cat, cat)
    top = sorted(members, key=lambda j: -(REC.rows[j]["quantity_sold"] or 0))[:k]
    items = []
    for rank, j in enumerate(top):
        r = REC.rows[j]
        reasons = [f"Thuộc nhóm «{name}»."]
        if r.get("quantity_sold"):
            reasons.append(f"Đã bán {r['quantity_sold']:,} sản phẩm.".replace(",", "."))
        if r.get("review_count"):
            reasons.append(f"Được đánh giá {r['rating_average']:.1f}★ từ {r['review_count']} lượt.")
        items.append(card(j, {"labels": ["Bán chạy nhất"] if rank == 0 else [], "reasons": reasons}))
    n = f"{len(members):,}".replace(",", ".")  # 1.990 kiểu Việt; chỉ đổi dấu trong con số, không đổi trong câu
    summary = (f"Nhóm «{name}» có {n} sản phẩm; đây là {len(items)} món bán chạy nhất. "
               "Muốn tìm món cụ thể trong nhóm, hãy gõ mô tả vào ô tìm kiếm.")
    return {"summary": summary, "items": items, "related": [], "novelty": None, "photo": None,
            "ms": round((time.perf_counter() - t) * 1000), "model": None, "category": {"id": cat, "name": name}}


@app.post("/api/search")
def search(text: str = Form(""), k: int = Form(12), model: str = Form(""), cat: str = Form(""),
           image: UploadFile | None = File(None)):
    if cat:
        return browse_category(cat, max(1, min(int(k), 24)))
    text = " ".join(text.split())[:MAX_TEXT]
    img = read_image(image)
    if not text and img is None:
        raise HTTPException(400, "Hãy nhập mô tả hoặc tải ảnh lên.")
    REC.sync_overlay()
    t = time.perf_counter()
    m = REC.model_key(model or None)
    res = REC.recommend(text or None, img, k=max(1, min(int(k), 24)), text_model=m)
    ms = round((time.perf_counter() - t) * 1000)
    m = res.get("text_model", m)  # có ảnh + model SigLIP 2 -> máy chủ chuyển sang LAION (xem recommender.recommend)
    if res.get("rejected"):
        return {"rejected": True, "summary": res["summary"], "ms": ms, "model": m}
    items = [card(it["idx"], {"labels": it["labels"], "reasons": it["reasons"]}) for it in res["items"]]
    return {"summary": res["summary"], "items": items, "related": [card(r["idx"], {"why": r["why"]}) for r in res["related"]],
            "novelty": res.get("novelty"), "photo": res.get("photo"), "ms": ms, "model": m}


@app.get("/api/product/{idx}")
def product(idx: int):
    if not 0 <= idx < len(REC.rows):
        raise HTTPException(404, "Không có sản phẩm này.")
    r, kg = REC.rows[idx], REC.kg
    # các bộ ba KG của sản phẩm: phần "đồ thị tri thức" hiển thị cho người dùng
    triples = [("thuộc danh mục", " > ".join(kg.category_names(idx)))]
    if r["brand_name"] and r["brand_name"] != "No Brand":
        triples.append(("thương hiệu", r["brand_name"]))
    if r["seller_name"]:
        triples.append(("bán bởi", r["seller_name"]))
    if r.get("origin"):
        triples.append(("xuất xứ", r["origin"]))
    related = [card(j, {"why": why}) for j, why in kg.related(idx, limit=8)]
    return {**card(idx), "category_path": kg.category_names(idx), "origin": r.get("origin") or None,
            "triples": [{"rel": a, "value": b} for a, b in triples], "related": related}


@app.get("/api/advise/examples")
def advise_examples(model: str = ""):
    cache, m = advisor.load_cache(), REC.model_key(model or None)
    return [{"query": q, "cached": advisor._key(q, m) in cache} for q in advisor.EXAMPLES]


def _pick_json(p):
    return {"mon": p["mon"], "truy_van": p["truy_van"], "weak": p["weak"],
            "item": card(p["item"]["idx"]) if p.get("item") else None}


@app.get("/api/advise")
def advise(q: str, model: str = "", prev_q: str = "", prev_ids: str = ""):
    """Server-Sent Events: mỗi sự kiện là một dòng `data: {...}`; giao diện cập nhật dần (hiểu ý -> tìm -> viết).
    prev_q + prev_ids (chỉ số sản phẩm, cách nhau bởi dấu phẩy): lượt trước, để hiểu câu hỏi tiếp."""
    q = " ".join(q.split())[:MAX_TEXT]
    prev_q = " ".join(prev_q.split())[:MAX_TEXT]
    ids = [int(x) for x in prev_ids.split(",") if x.strip().isdigit()][:advisor.MAX_CTX]
    if len(q) < 3:
        raise HTTPException(400, "Hãy mô tả nhu cầu của bạn.")
    m = REC.model_key(model or None)
    if not ADVISOR_FREE and advisor._key(q, m) not in advisor.load_cache():
        raise HTTPException(403, "Bản dùng thử chỉ chạy các câu hỏi mẫu.")
    REC.sync_overlay()

    def events():
        for ev in advisor.advise(REC, q, text_model=m, prev_q=prev_q, prev_ids=ids):
            ev = dict(ev)
            if "picks" in ev:
                ev["picks"] = [_pick_json(p) for p in ev["picks"]]
            if "ids" in ev:  # hỏi về món đã gợi ý: gửi thẻ của chính các món đó
                ev["focus"] = [card(j) for j in ev.pop("ids")]
            ev.pop("query", None)
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/img/{name}")
def img(name: str):
    if not SAFE_FILE.match(name):
        raise HTTPException(404)
    for d in IMG_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    raise HTTPException(404)


# ---- giao diện đã dựng (React) ----
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        if path and os.path.isfile(f) and os.path.commonpath([os.path.abspath(f), DIST]) == os.path.abspath(DIST):
            return FileResponse(f)
        return FileResponse(os.path.join(DIST, "index.html"))
else:
    @app.get("/")
    def no_ui():
        return JSONResponse({"message": "Chưa dựng giao diện: cd web/frontend && npm install && npm run build",
                             "api_docs": "/api/docs"})


if __name__ == "__main__":
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8000")), log_level="warning")
