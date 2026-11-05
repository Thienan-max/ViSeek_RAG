# -*- coding: utf-8 -*-
"""ViSeek: backend FastAPI. Lớp bọc mỏng quanh phần lõi có sẵn (scripts/recommender.py, advisor.py, kg.py);
không có logic tìm kiếm riêng ở đây.

    cd web/frontend && npm install && npm run build      # dựng giao diện một lần (ra web/frontend/dist)
    python -X utf8 web/server.py                          # -> http://127.0.0.1:8000

Biến môi trường: PORT (mặc định 8000), HOST (mặc định 127.0.0.1), ADVISOR_FREE (1 = cho câu tư vấn tự do; mặc định 1).
"""
import io, json, os, re, sys, time

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from recommender import Recommender, product_url, vnd  # noqa: E402
import advisor  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MAX_TEXT, MAX_SIDE, MAX_UPLOAD = 200, 1024, 10 * 1024 * 1024
ADVISOR_FREE = os.environ.get("ADVISOR_FREE", "1") == "1"
IMG_DIRS = [os.path.join(ROOT, "data", "images"), os.path.join(ROOT, "data", "user_added", "images")]
SAFE_FILE = re.compile(r"^[A-Za-z0-9_\-]{1,120}\.jpg$")  # chặn đường dẫn kiểu ../ khi phục vụ ảnh
DIST = os.path.join(ROOT, "web", "frontend", "dist")

print("Đang nạp model và chỉ mục...", flush=True)
REC = Recommender()
print(f"Sẵn sàng: {len(REC.rows):,} sản phẩm", flush=True)
app = FastAPI(title="ViSeek API", docs_url="/api/docs", openapi_url="/api/openapi.json")


# ---- tiện ích ----
def image_url(row):
    """Ảnh từ máy (không phụ thuộc CDN); sản phẩm người dùng đề xuất đã có sẵn data URI."""
    return row["thumbnail_url"] if row.get("user_added") else f"/img/{row['image_file']}"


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
            "advisor_free": ADVISOR_FREE}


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


@app.post("/api/search")
def search(text: str = Form(""), k: int = Form(12), image: UploadFile | None = File(None)):
    text = " ".join(text.split())[:MAX_TEXT]
    img = read_image(image)
    if not text and img is None:
        raise HTTPException(400, "Hãy nhập mô tả hoặc tải ảnh lên.")
    REC.sync_overlay()
    t = time.perf_counter()
    res = REC.recommend(text or None, img, k=max(1, min(int(k), 24)))
    ms = round((time.perf_counter() - t) * 1000)
    if res.get("rejected"):
        return {"rejected": True, "summary": res["summary"], "ms": ms}
    items = [card(it["idx"], {"labels": it["labels"], "reasons": it["reasons"]}) for it in res["items"]]
    return {"summary": res["summary"], "items": items, "related": [card(r["idx"], {"why": r["why"]}) for r in res["related"]],
            "novelty": res.get("novelty"), "photo": res.get("photo"), "ms": ms}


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
def advise_examples():
    cache = advisor.load_cache()
    return [{"query": q, "cached": advisor._key(q) in cache} for q in advisor.EXAMPLES]


def _pick_json(p):
    return {"mon": p["mon"], "truy_van": p["truy_van"], "weak": p["weak"],
            "item": card(p["item"]["idx"]) if p.get("item") else None}


@app.get("/api/advise")
def advise(q: str):
    """Server-Sent Events: mỗi sự kiện là một dòng `data: {...}`; giao diện cập nhật dần (hiểu ý -> tìm -> viết)."""
    q = " ".join(q.split())[:MAX_TEXT]
    if len(q) < 3:
        raise HTTPException(400, "Hãy mô tả nhu cầu của bạn.")
    if not ADVISOR_FREE and advisor._key(q) not in advisor.load_cache():
        raise HTTPException(403, "Bản dùng thử chỉ chạy các câu hỏi mẫu.")
    REC.sync_overlay()

    def events():
        for ev in advisor.advise(REC, q):
            ev = dict(ev)
            if "picks" in ev:
                ev["picks"] = [_pick_json(p) for p in ev["picks"]]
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
