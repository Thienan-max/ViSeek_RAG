# -*- coding: utf-8 -*-
"""Web demo: gợi ý mua hàng từ text và/hoặc ảnh (Tiki, tiếng Việt). Không dùng API ngoài.

Chạy cục bộ:   python app/app.py            -> http://127.0.0.1:7860
Trang quản trị (duyệt sản phẩm người dùng đề xuất): đặt biến môi trường ADMIN_PASSWORD trước khi chạy
    -> http://127.0.0.1:7861 (chỉ mở trên máy này, đăng nhập tên "admin"). Không đặt thì không mở trang quản trị.
Link công khai tạm thời (72 giờ) cho trang người dùng: SHARE=1. Trang quản trị không bao giờ được chia sẻ.
Tab "Tư vấn" cần LM Studio bật server và có model google/gemma-4-e2b (scripts/advisor.py). Khi SHARE=1, tab này mặc định
chỉ chạy các câu mẫu đã lưu sẵn (ADVISOR_FREE=1 để mở câu hỏi tự do). Chạy sẵn câu mẫu: python scripts/advisor.py --warm
Cho phép máy khác trong mạng LAN truy cập: GRADIO_SERVER_NAME=0.0.0.0 (và PORT nếu cần)
"""
import html, os, re, sys, time

import gradio as gr
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from recommender import Recommender, vnd  # noqa: E402
from user_products import Store  # noqa: E402
import advisor  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MAX_TEXT = 200
MAX_SIDE = 1024
print("Đang nạp model và chỉ mục...", flush=True)
REC = Recommender()
STORE = Store(ROOT)
LEAF_CHOICES = REC.leaf_choices()
print(f"Sẵn sàng: {len(REC.rows):,} sản phẩm ({REC.n_user_added} do người dùng đề xuất)", flush=True)

CSS = """
<style>
.rc-wrap{display:flex;flex-direction:column;gap:12px}
.rc-sum{padding:10px 14px;border-radius:10px;border:1px solid rgba(128,128,128,.35);line-height:1.5}
.rc-warn{border-color:#d9822b;background:rgba(217,130,43,.12)}
.rc-info{border-color:#0b74de;background:rgba(11,116,222,.10)}
.rc-new{background:#2e9d5b}
.rc-plan{background:#5b6b8c}
.rc-weakb{background:#b8571a}
.rc-card{display:flex;gap:14px;padding:12px;border-radius:12px;border:1px solid rgba(128,128,128,.35)}
.rc-card img{width:120px;height:120px;object-fit:cover;border-radius:8px;flex:none;background:rgba(128,128,128,.15)}
.rc-body{min-width:0;flex:1}
.rc-title{font-weight:600;line-height:1.35;color:inherit;text-decoration:none;display:block}
.rc-title:hover{text-decoration:underline}
.rc-price{font-size:1.15em;font-weight:700;margin:4px 0}
.rc-meta{opacity:.75;font-size:.9em}
.rc-badges{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}
.rc-badge{background:#0b74de;color:#fff;border-radius:999px;padding:2px 10px;font-size:.8em;font-weight:600}
.rc-why{margin:6px 0 0;padding-left:18px;font-size:.9em}
.rc-sub{font-weight:600;margin-top:6px}
.rc-rel{display:flex;gap:10px;align-items:center;padding:8px;border-radius:10px;border:1px dashed rgba(128,128,128,.4)}
.rc-rel img{width:56px;height:56px;border-radius:6px;object-fit:cover;flex:none}
@media (max-width:600px){.rc-card img{width:84px;height:84px}}
</style>
"""


def esc(s):
    return html.escape(str(s or ""), quote=True)


def img_tag(url):
    return f'<img src="{esc(url)}" alt="" loading="lazy" referrerpolicy="no-referrer" onerror="this.style.visibility=\'hidden\'">'


def title(url, text):
    """Tên sản phẩm có link Tiki; sản phẩm người dùng đề xuất (url None) thì không có link."""
    if not url:
        return f'<span class="rc-title">{esc(text)} <span class="rc-badge rc-new">Người dùng đề xuất</span></span>'
    return f'<a class="rc-title" href="{esc(url)}" target="_blank" rel="noopener noreferrer">{esc(text)}</a>'


def render(res, ms):
    if res.get("rejected"):  # ảnh và chữ mâu thuẫn: không trả gợi ý, hướng dẫn người dùng sửa
        return (CSS + f'<div class="rc-sum rc-warn">⚠️ {esc(res["summary"])}</div>')
    parts = [CSS, '<div class="rc-wrap">']
    nv, ph = res.get("novelty"), res.get("photo")
    if ph and not ph["is_product"]:
        parts.append(f'<div class="rc-sum rc-warn">⚠️ Ảnh này có vẻ không phải ảnh sản phẩm (giống {esc(ph["junk_label_vi"])}). '
                     'Kết quả bên dưới có thể không liên quan; hãy thử ảnh chụp rõ sản phẩm.</div>')
    elif nv and nv["is_novel"]:  # ảnh không giống rõ rệt sản phẩm nào: báo mềm, vẫn hiện sản phẩm gần nhất
        parts.append(f'<div class="rc-sum rc-info">🔎 Ảnh này không giống rõ rệt sản phẩm nào trong kho '
                     f'(độ tương đồng cao nhất {nv["top1"]:.2f}). Có thể kho chưa có sản phẩm này, hoặc ảnh chụp '
                     f'khác nhiều so với ảnh sản phẩm. Dưới đây là các sản phẩm gần nhất. '
                     f'Nếu đây là sản phẩm mới, bạn có thể đề xuất thêm ở khung «Đề xuất» bên trái.</div>')
    score = (f' · độ giống ảnh cao nhất {nv["top1"]:.2f} (ngưỡng báo «ảnh lạ» {nv["threshold"]:.2f})') if nv else ""
    parts.append(f'<div class="rc-sum">{esc(res["summary"])} <span class="rc-meta">⚡ {ms:.0f} ms{score}</span></div>')
    for it in res["items"]:
        badges = "".join(f'<span class="rc-badge">{esc(t)}</span>' for t in it["labels"])
        meta = [esc(it["category"].split(" > ")[-1])]
        if it["brand"] and it["brand"] != "No Brand":
            meta.append("Thương hiệu " + esc(it["brand"]))
        if it["seller"]:
            meta.append("Bán bởi " + esc(it["seller"]))
        why = "".join(f"<li>{esc(w)}</li>" for w in it["reasons"])
        parts.append(
            f'<div class="rc-card">{img_tag(it["thumbnail"])}<div class="rc-body">'
            + title(it["url"], f'{it["rank"]}. {it["name"]}') +
            f'<div class="rc-price">{esc(it["price_text"])}</div>'
            f'<div class="rc-badges">{badges}</div>'
            f'<div class="rc-meta">{" · ".join(meta)}</div>'
            f'<ul class="rc-why">{why}</ul></div></div>')
    if res["related"]:
        parts.append('<div class="rc-sub">Có thể bạn cũng quan tâm</div>')
        for r in res["related"]:
            parts.append(
                f'<div class="rc-rel">{img_tag(r["thumbnail"])}<div>' + title(r["url"], r["name"]) +
                f'<div class="rc-meta">{esc(r["price_text"])} · {esc(r["why"])}</div></div></div>')
    parts.append("</div>")
    return "".join(parts)


def search(text, image, k):
    """Trả (HTML kết quả, trạng thái khung đề xuất, danh mục gợi ý cho khung đề xuất)."""
    text = (text or "").strip()[:MAX_TEXT]
    if not text and image is None:
        return '<div class="rc-sum">Hãy nhập mô tả sản phẩm hoặc tải lên một ảnh.</div>', gr.update(), gr.update()
    REC.sync_overlay()  # có sản phẩm mới được duyệt thì nạp vào (chỉ kiểm tra thời điểm sửa file, rất nhẹ)
    if image is not None:
        image = image.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))  # giới hạn kích thước để tránh tốn RAM/CPU
    t = time.perf_counter()
    res = REC.recommend(text or None, image, k=int(k))
    html_out = render(res, (time.perf_counter() - t) * 1000)
    if image is None or res.get("rejected"):
        return html_out, gr.update(), gr.update()
    is_new = res["novelty"]["is_novel"] and res["photo"]["is_product"]
    leaf = REC.suggest_leaf(REC.encode_image(image))
    return html_out, gr.update(open=is_new), gr.update(value=leaf)


def propose(image, name, leaf, price):
    if image is None:
        return "⚠️ Hãy tải ảnh sản phẩm ở khung «Ảnh sản phẩm» phía trên trước."
    image = image.convert("RGB"); image.thumbnail((MAX_SIDE, MAX_SIDE))
    ok, msg = STORE.submit(REC, image, name, leaf, price)
    return ("✅ " if ok else "⚠️ ") + msg


def _md_inline(s):
    """Lời LLM: thoát HTML rồi chỉ giữ **đậm** và xuống dòng."""
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return s.replace("\n", "<br>")


def _label(x):
    """Tên món để hiển thị: dùng truy vấn tìm kiếm (luôn là tiếng Việt có dấu); 'mon' của LLM đôi khi là
    kiểu biến lập trình ('kem_chong_nang')."""
    s = x["truy_van"]
    return s[:1].upper() + s[1:]


def render_advice(st):
    """st: trạng thái gộp từ các sự kiện của advisor.advise."""
    parts = [CSS, '<div class="rc-wrap">']
    if st.get("note"):
        parts.append(f'<div class="rc-sum rc-warn">{esc(st["note"])}</div>')
    if st.get("items"):
        chips = " ".join(f'<span class="rc-badge rc-plan">{esc(_label(x))}</span>' for x in st["items"])
        budget = f' · lọc giá ≤ {vnd(st["budget"])}' if st.get("budget") else ""
        parts.append(f'<div class="rc-sum">🧭 Mình hiểu bạn cần: {chips}<span class="rc-meta">{budget}</span></div>')
    for pk in st.get("picks", []):
        head = f'<div class="rc-sub">{esc(_label(pk))}'
        if pk["weak"]:
            head += ' <span class="rc-badge rc-weakb">kho chưa có món đúng · đây là món gần nhất</span>'
        parts.append(head + "</div>")
        it = pk["item"]
        if it is None:
            parts.append('<div class="rc-sum rc-meta">Không tìm thấy sản phẩm phù hợp (hoặc trong ngân sách).</div>')
            continue
        why = "".join(f"<li>{esc(w)}</li>" for w in it["reasons"][1:3])
        parts.append(f'<div class="rc-card">{img_tag(it["thumbnail"])}<div class="rc-body">' + title(it["url"], it["name"]) +
                     f'<div class="rc-price">{esc(it["price_text"])}</div>'
                     f'<div class="rc-meta">{esc(it["category"].split(" > ")[-1])}</div><ul class="rc-why">{why}</ul></div></div>')
    if st.get("waiting_text"):
        parts.append('<div class="rc-sum rc-meta">✍️ Đang viết lời tư vấn…</div>')
    if st.get("text"):
        parts.append(f'<div class="rc-sum rc-info"><b>💬 Lời khuyên</b><br>{_md_inline(st["text"])}</div>')
    if st.get("hoi_tiep"):
        parts.append('<div class="rc-meta">Bạn có thể hỏi tiếp: ' + " · ".join(f"«{esc(h)}»" for h in st["hoi_tiep"]) + "</div>")
    if st.get("timing"):
        t = st["timing"]
        parts.append(f'<div class="rc-meta">⏱️ hiểu ý {t["planner_s"]} s · tìm {t["retrieval_s"]} s · viết {t["writer_s"]} s · '
                     f'tổng {t["total_s"]} s{" (kết quả đã chạy sẵn)" if st.get("cached") else ""} · lời khuyên do '
                     f'{esc(advisor.LLM_MODEL)} chạy cục bộ viết, có thể sai</div>')
    parts.append("</div>")
    return "".join(parts)


def advise_ui(query):
    query = " ".join((query or "").split())[:MAX_TEXT]
    if len(query) < 3:
        yield render_advice({"note": "Hãy mô tả nhu cầu của bạn, ví dụ: «chuẩn bị đi cắm trại 2 ngày 1 đêm»."})
        return
    REC.sync_overlay()
    if not ADVISOR_FREE and advisor._key(query) not in advisor.load_cache():
        yield render_advice({"note": "Bản dùng thử công khai chỉ chạy các câu hỏi mẫu bên dưới (máy chủ là một laptop "
                                     "chạy CPU). Hãy bấm một câu mẫu."})
        return
    st = {}
    yield render_advice({"note": "🧭 Đang hiểu nhu cầu của bạn… (khoảng 8–10 giây trên CPU)"})
    for ev in advisor.advise(REC, query):
        s = ev["stage"]
        if s == "smalltalk":
            yield render_advice({"note": ev["message"]})
            return
        if s == "busy":
            yield render_advice({"note": "Máy đang trả lời một câu tư vấn khác. Vui lòng thử lại sau ít giây, "
                                         "hoặc bấm một câu hỏi mẫu (trả lời ngay)."})
            return
        if s == "error":
            yield render_advice({"note": ev["message"]})
            return
        if s == "cached":
            yield render_advice({**ev, "cached": True})
            return
        if s == "plan":
            st.update(items=ev["items"], hoi_tiep=ev["hoi_tiep"], budget=ev["budget"])
        elif s == "picks":
            st.update(picks=ev["picks"], waiting_text=True)
        elif s == "text":
            st.update(text=ev["text"], waiting_text=False)
        elif s == "done":
            st.update(ev, waiting_text=False)
        yield render_advice(st)


ADVISOR_FREE = os.environ.get("ADVISOR_FREE", "0" if os.environ.get("SHARE") == "1" else "1") == "1"

with gr.Blocks(title="Gợi ý mua hàng từ text và ảnh (Tiki)") as demo:
    gr.Markdown("# 🛍️ Gợi ý mua hàng từ chữ và ảnh\n"
                "Gõ mô tả bằng tiếng Việt, tải ảnh lên, hoặc dùng cả hai. Hệ thống tìm trong **57.031 sản phẩm Tiki** "
                "bằng mô hình đa ngôn ngữ, không cần dịch.")
    with gr.Tab("🔎 Tìm kiếm"):
        with gr.Row():
            with gr.Column(scale=2):
                txt = gr.Textbox(label="Bạn muốn tìm gì?", placeholder="ví dụ: nồi chiên không dầu 5 lít", max_lines=3)
                img = gr.Image(label="Ảnh sản phẩm (không bắt buộc)", type="pil", sources=["upload", "clipboard"])
                k = gr.Slider(3, 10, value=5, step=1, label="Số gợi ý")
                btn = gr.Button("Tìm gợi ý", variant="primary")
                gr.Examples(examples=[["nồi chiên không dầu 5 lít"], ["ốp lưng iphone 15 pro max chống sốc"],
                                      ["giày boots nam da bò"], ["bình giữ nhiệt 500ml"], ["sách học tiếng Anh cho trẻ em"]],
                            inputs=[txt])
                with gr.Accordion("➕ Không thấy đúng sản phẩm? Đề xuất thêm vào kho", open=False) as acc:
                    gr.Markdown("Dùng ảnh bạn đã tải lên ở trên. Đề xuất chỉ xuất hiện trong kết quả tìm kiếm "
                                "**sau khi quản trị viên duyệt**.")
                    p_name = gr.Textbox(label="Tên sản phẩm", max_lines=2, max_length=200)
                    p_cat = gr.Dropdown(choices=LEAF_CHOICES, label="Danh mục (đã gợi ý theo ảnh, có thể gõ để tìm)",
                                        filterable=True)
                    p_price = gr.Number(label="Giá tham khảo (₫, không bắt buộc)", precision=0, minimum=0)
                    p_btn = gr.Button("Gửi đề xuất")
                    p_status = gr.Markdown()
            with gr.Column(scale=3):
                out = gr.HTML()
    with gr.Tab("💬 Tư vấn"):
        gr.Markdown("Mô tả **nhu cầu hoặc hoàn cảnh** thay vì tên sản phẩm. Mô hình ngôn ngữ chạy cục bộ tách thành các "
                    "món cần mua, hệ thống tìm từng món trong kho rồi viết lời khuyên **chỉ dựa trên sản phẩm tìm được**. "
                    "Câu hỏi mới mất khoảng 10–17 giây trên CPU; câu mẫu đã chạy sẵn nên hiện ngay.")
        with gr.Row():
            with gr.Column(scale=2):
                a_txt = gr.Textbox(label="Bạn cần chuẩn bị gì?", max_lines=3, interactive=ADVISOR_FREE,
                                   placeholder="ví dụ: chuẩn bị đi cắm trại 2 ngày 1 đêm" if ADVISOR_FREE
                                   else "bản dùng thử công khai: hãy bấm một câu mẫu bên dưới")
                a_btn = gr.Button("Tư vấn cho mình", variant="primary")
                gr.Examples(examples=[[q] for q in advisor.EXAMPLES], inputs=[a_txt], label="Câu mẫu (trả lời ngay)")
            with gr.Column(scale=3):
                a_out = gr.HTML()
    btn.click(search, [txt, img, k], [out, acc, p_cat], api_name="search")
    txt.submit(search, [txt, img, k], [out, acc, p_cat], api_name=False)
    p_btn.click(propose, [img, p_name, p_cat, p_price], p_status, api_name=False)
    # concurrency 3: yêu cầu thứ hai chạm khoá trong advisor và được báo "đang bận" ngay, thay vì xếp hàng 15 giây
    a_btn.click(advise_ui, a_txt, a_out, api_name="advise", concurrency_limit=3)
    a_txt.submit(advise_ui, a_txt, a_out, api_name=False, concurrency_limit=3)
    gr.Markdown("<small>Demo học thuật: dữ liệu sản phẩm thu thập từ Tiki, mọi liên kết dẫn về Tiki. "
                "Hệ thống còn yếu với truy vấn ý định mơ hồ và với các loại hàng có ít sản phẩm trong kho. "
                "Không phải trang chính thức của Tiki.</small>")

demo.queue(default_concurrency_limit=2, max_size=20)

if __name__ == "__main__":
    pw = os.environ.get("ADMIN_PASSWORD")
    if pw:  # trang quản trị: cùng tiến trình (dùng chung model, không tốn thêm RAM), chỉ nghe trên máy này
        from admin import build_admin
        admin = build_admin(REC, STORE)
        admin.queue(default_concurrency_limit=1)
        admin.launch(server_name="127.0.0.1", server_port=int(os.environ.get("ADMIN_PORT", "7861")),
                     auth=("admin", pw), prevent_thread_lock=True, show_error=True)
        print(f"Trang quản trị: http://127.0.0.1:{os.environ.get('ADMIN_PORT', '7861')} (tên đăng nhập: admin)", flush=True)
    else:
        print("Chưa đặt ADMIN_PASSWORD: không mở trang quản trị.", flush=True)
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("PORT", "7860")), max_file_size="10mb", show_error=False,
                share=os.environ.get("SHARE") == "1")
