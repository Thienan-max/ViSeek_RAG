# -*- coding: utf-8 -*-
"""Hàng chờ sản phẩm do người dùng đề xuất -> người quản trị duyệt -> lớp phủ data/user_added/.

Vòng đời một đề xuất:
  data/pending/<pid>/{image.jpg, meta.json}   người dùng gửi (CHƯA vào chỉ mục)
  -> duyệt:   ảnh chép sang data/user_added/images/, vector nối vào img.npy/txt.npy, dòng mới vào products.jsonl,
              thư mục đề xuất chuyển sang data/approved/
  -> từ chối: thư mục đề xuất chuyển sang data/rejected/
Dữ liệu gốc (tiki_final.jsonl, vector_store/) không bao giờ bị sửa. Xoá data/user_added/ là về lại như ban đầu.
"""
import json, os, shutil, threading, time, uuid

import numpy as np

MAX_PENDING = 200        # chặn spam khi cả lớp dùng thử
NAME_MIN, NAME_MAX = 3, 200
PRICE_MAX = 1_000_000_000


class Store:
    def __init__(self, root):
        d = os.path.join(root, "data")
        self.pending, self.approved, self.rejected = (os.path.join(d, x) for x in ("pending", "approved", "rejected"))
        self.overlay = os.path.join(d, "user_added")
        self._lock = threading.Lock()
        for p in (self.pending, self.approved, self.rejected, os.path.join(self.overlay, "images")):
            os.makedirs(p, exist_ok=True)

    # ---- phía người dùng ----
    def submit(self, rec, image, name, leaf_id, price=None):
        """Lưu đề xuất vào hàng chờ. Trả (ok, thông báo)."""
        name = " ".join((name or "").split())
        if image is None:
            return False, "Cần có ảnh sản phẩm."
        if not NAME_MIN <= len(name) <= NAME_MAX:
            return False, f"Tên sản phẩm cần dài {NAME_MIN}–{NAME_MAX} ký tự."
        if leaf_id not in rec.kg.by_leaf:
            return False, "Hãy chọn danh mục trong danh sách."
        try:
            price = int(price) if price not in (None, "") else 0
        except (TypeError, ValueError):
            return False, "Giá phải là số."
        if not 0 <= price <= PRICE_MAX:
            return False, "Giá không hợp lệ."
        if len(os.listdir(self.pending)) >= MAX_PENDING:
            return False, "Hàng chờ đã đầy, vui lòng thử lại sau."
        img = image.convert("RGB"); img.thumbnail((800, 800))
        iv = rec.encode_image(img)
        photo = rec.photo_check(iv)
        if not photo["is_product"]:
            return False, (f"Ảnh này có vẻ không phải ảnh sản phẩm (giống {photo['junk_label_vi']}). "
                           "Vui lòng chụp rõ sản phẩm rồi gửi lại.")
        now = time.time()  # mã có mili-giây để thứ tự hàng chờ đúng thứ tự gửi
        pid = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + f"{int(now * 1000) % 1000:03d}-" + uuid.uuid4().hex[:6]
        d = os.path.join(self.pending, pid); os.makedirs(d)
        img.save(os.path.join(d, "image.jpg"), quality=90)
        meta = {"pid": pid, "name": name, "leaf": leaf_id, "price": price, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "novelty": rec.novelty(iv), "photo": photo,
                "nearest": [[j, round(s, 3)] for j, s in rec.nearest(iv, 3)]}
        json.dump(meta, open(os.path.join(d, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        return True, "Đã gửi đề xuất. Sản phẩm sẽ xuất hiện trong kết quả tìm kiếm sau khi được quản trị viên duyệt."

    # ---- phía quản trị ----
    def list_pending(self):
        out = []
        for pid in sorted(os.listdir(self.pending)):
            p = os.path.join(self.pending, pid, "meta.json")
            if os.path.exists(p):
                out.append(json.load(open(p, encoding="utf-8")))
        return out

    def image_path(self, pid):
        return os.path.join(self.pending, pid, "image.jpg")

    def approve(self, rec, pid):
        with self._lock:  # hai lần bấm duyệt cùng lúc không được ghi chồng lớp phủ
            return self._approve(rec, pid)

    def _approve(self, rec, pid):
        d = os.path.join(self.pending, pid)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"không còn đề xuất {pid} trong hàng chờ")
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        from PIL import Image
        img = Image.open(os.path.join(d, "image.jpg")).convert("RGB")
        iv, tv = rec.encode_image(img), rec.encode_text(meta["name"], "goc")  # tên -> text index (model gốc; model fine-tune mã hoá lại khi nạp lớp phủ)
        fname = pid + ".jpg"
        shutil.copy(os.path.join(d, "image.jpg"), os.path.join(self.overlay, "images", fname))
        same_leaf = rec.kg.by_leaf[meta["leaf"]][0]
        row = {"id": "U-" + pid, "name": meta["name"], "brand_name": "No Brand", "price": meta["price"],
               "original_price": meta["price"], "discount": 0, "discount_rate": 0, "rating_average": 0,
               "review_count": 0, "quantity_sold": 0, "thumbnail_url": "",
               "primary_category_name": rec.kg.cat_name.get(meta["leaf"], ""),
               "primary_category_path": rec.rows[same_leaf]["primary_category_path"],
               "url_path": "", "seller_name": "Người dùng đề xuất", "origin": "", "image_file": fname,
               "user_added": True, "approved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        # thứ tự ghi: vector trước, products.jsonl sau cùng (ghi tạm rồi thay thế) -> app chỉ thấy trạng thái hoàn chỉnh
        jl = os.path.join(self.overlay, "products.jsonl")
        rows = [json.loads(l) for l in open(jl, encoding="utf-8") if l.strip()] if os.path.exists(jl) else []
        for key, v in (("img", iv), ("txt", tv)):
            p = os.path.join(self.overlay, f"{key}.npy")
            old = np.load(p)[:len(rows)] if os.path.exists(p) else np.zeros((0, len(v)), np.float32)
            np.save(p + ".tmp.npy", np.vstack([old, v[None].astype(np.float32)]))
            os.replace(p + ".tmp.npy", p)
        for r in rows:
            r.pop("thumbnail_url", None); r["thumbnail_url"] = ""
        tmp = jl + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows + [row]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, jl)
        shutil.move(d, os.path.join(self.approved, pid))
        rec.sync_overlay()
        return row

    def reject(self, pid):
        if not os.path.isdir(os.path.join(self.pending, pid)):
            raise FileNotFoundError(f"không còn đề xuất {pid} trong hàng chờ")
        shutil.move(os.path.join(self.pending, pid), os.path.join(self.rejected, pid))
