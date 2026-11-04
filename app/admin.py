# -*- coding: utf-8 -*-
"""Trang quản trị: duyệt / từ chối sản phẩm người dùng đề xuất.
Không chạy riêng: app/app.py mở trang này trong cùng tiến trình khi có biến môi trường ADMIN_PASSWORD."""
import html

import gradio as gr
from PIL import Image
from recommender import vnd

DUP_WARN = 0.95  # ảnh gần trùng một sản phẩm đã có trong kho (cùng ngưỡng với reports/phase9_report.md)


def esc(s):
    return html.escape(str(s or ""), quote=True)


def build_admin(rec, store):
    def choices():
        return [(f'{m["created"]} · {m["name"][:60]}', m["pid"]) for m in store.list_pending()]

    def stats():
        return (f"**Đang chờ:** {len(store.list_pending())} · **Đã thêm vào kho:** {rec.n_user_added} sản phẩm · "
                f"**Tổng chỉ mục:** {len(rec.rows):,}")

    def show(pid):
        if not pid:
            return None, "Chọn một đề xuất ở danh sách bên trái."
        m = next((x for x in store.list_pending() if x["pid"] == pid), None)
        if m is None:
            return None, "Đề xuất này không còn trong hàng chờ."
        nv, ph = m["novelty"], m["photo"]
        cat = rec.kg.category_path_text(rec.kg.by_leaf[m["leaf"]][0]) if m["leaf"] in rec.kg.by_leaf else m["leaf"]
        warn = []
        if not ph["is_product"]:
            warn.append(f'Ảnh có vẻ không phải ảnh sản phẩm (giống {esc(ph["junk_label_vi"])})')
        near = [(j, s) for j, s in m.get("nearest", []) if j < len(rec.rows)]
        if near and near[0][1] >= DUP_WARN:
            warn.append(f"Có thể trùng sản phẩm đã có (độ giống {near[0][1]:.2f})")
        rows = "".join(
            f'<div style="display:flex;gap:8px;align-items:center;margin:4px 0">'
            f'<img src="{esc(rec.rows[j]["thumbnail_url"])}" style="width:56px;height:56px;object-fit:cover;border-radius:6px" referrerpolicy="no-referrer">'
            f'<div>{esc(rec.rows[j]["name"][:90])}<br><small>độ giống {s:.2f} · {esc(rec.kg.category_names(j)[-1] if rec.kg.category_names(j) else "")}</small></div></div>'
            for j, s in near)
        info = (f'<h3 style="margin:0 0 6px">{esc(m["name"])}</h3>'
                f'<div>Danh mục: {esc(cat)}</div>'
                f'<div>Giá: {vnd(m["price"])}</div>'
                f'<div>Gửi lúc: {esc(m["created"])} · mã {esc(m["pid"])}</div>'
                f'<div>Độ giống ảnh cao nhất với kho: {nv["top1"]:.2f} ({"ảnh lạ" if nv["is_novel"] else "giống sản phẩm đã có"})</div>'
                f'<div>Xác suất là ảnh sản phẩm: {ph["p_product"]:.2f}</div>'
                + (f'<div style="color:#d9822b;font-weight:600;margin-top:6px">⚠️ ' + "<br>⚠️ ".join(warn) + "</div>" if warn else "")
                + f'<div style="margin-top:10px;font-weight:600">3 sản phẩm giống nhất trong kho</div>{rows}')
        return Image.open(store.image_path(pid)), info

    def act(pid, approve):
        if not pid:
            return gr.update(), "⚠️ Chưa chọn đề xuất.", stats(), None, ""
        try:
            if approve:
                row = store.approve(rec, pid)
                msg = f"✅ Đã duyệt «{row['name']}». Sản phẩm đã vào chỉ mục, tìm thử ở trang người dùng."
            else:
                store.reject(pid)
                msg = "🗑️ Đã từ chối (chuyển sang data/rejected/)."
        except FileNotFoundError as e:
            msg = f"⚠️ {e}"
        return gr.update(choices=choices(), value=None), msg, stats(), None, ""

    def refresh():
        return gr.update(choices=choices(), value=None), stats()

    with gr.Blocks(title="Quản trị: duyệt sản phẩm đề xuất") as admin:
        gr.Markdown("# 🛠️ Duyệt sản phẩm người dùng đề xuất\n"
                    "Sản phẩm chỉ vào chỉ mục tìm kiếm khi được duyệt. Dữ liệu gốc không bị sửa; "
                    "sản phẩm đã duyệt nằm ở `data/user_added/` (xoá thư mục đó là về như ban đầu).")
        st = gr.Markdown(stats())
        with gr.Row():
            with gr.Column(scale=1):
                lst = gr.Radio(choices=choices(), label="Hàng chờ", value=None)
                rf = gr.Button("🔄 Tải lại danh sách")
            with gr.Column(scale=2):
                with gr.Row():
                    im = gr.Image(label="Ảnh người dùng gửi", type="pil", interactive=False, height=320)
                    info = gr.HTML()
                with gr.Row():
                    ok = gr.Button("✅ Duyệt", variant="primary")
                    no = gr.Button("🗑️ Từ chối", variant="stop")
                msg = gr.Markdown()
        lst.change(show, lst, [im, info])
        rf.click(refresh, None, [lst, st])
        ok.click(lambda p: act(p, True), lst, [lst, msg, st, im, info])
        no.click(lambda p: act(p, False), lst, [lst, msg, st, im, info])
        admin.load(refresh, None, [lst, st])
    return admin
