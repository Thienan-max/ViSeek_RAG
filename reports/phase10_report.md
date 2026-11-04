# GĐ 10: Đề xuất sản phẩm mới + duyệt, lọc ảnh rác, sửa xếp hạng tìm bằng ảnh

Ngày: 2026-11-04. Mã: `scripts/user_products.py` (mới), `app/admin.py` (mới), `scripts/recommender.py`
(lớp phủ, `photo_check`, `promote_exact_image`, khoá luồng), `app/app.py` (khung đề xuất, băng ảnh rác, mở trang quản trị).
Số liệu: `reports/phase10_image_rank.json`.

## 1. Luồng đề xuất → duyệt
1. Người dùng tìm bằng ảnh. Nếu ảnh lạ (GĐ 9) và là ảnh sản phẩm, khung «Đề xuất» tự mở, danh mục được gợi ý sẵn
   (danh mục lá phổ biến nhất trong 10 ảnh gần nhất).
2. Gửi đề xuất → `data/pending/<mã>/` (ảnh + meta.json), **chưa vào chỉ mục**. Chặn: ảnh rác, tên ngoài 3–200 ký tự,
   danh mục không có, giá ngoài 0–1 tỷ, hàng chờ ≥ 200.
3. Trang quản trị (cổng 7861, chỉ `127.0.0.1`, đăng nhập `admin` + `ADMIN_PASSWORD`) hiện ảnh, thông tin,
   điểm ảnh lạ, xác suất ảnh sản phẩm, 3 sản phẩm giống nhất (cảnh báo nếu cos ≥ 0.95, có thể trùng).
4. Duyệt → mã hoá ảnh + tên, ghi vào lớp phủ `data/user_added/` (img.npy, txt.npy, products.jsonl, images/),
   nạp lại chỉ mục, KG, BM25 trong ~6 giây (BM25 dựng lại toàn bộ chiếm phần lớn). Từ chối → `data/rejected/`.
- Dữ liệu gốc không bị sửa; xoá `data/user_added/` là về như ban đầu.
- Trang quản trị chạy cùng tiến trình với app người dùng nên không nạp model lần hai.
- Dựng chỉ mục mới ở ngoài khoá, hoán đổi trong khoá (`Recommender.lock`): truy vấn không thấy trạng thái nửa vời.

Thử trọn vòng (tầng backend): sản phẩm «… ZQX999» sau khi duyệt đứng hạng 1 khi tìm «zqx999», hạng 3 khi tìm
«viên thả bồn cầu»; còn nguyên sau khi khởi động lại; duyệt lại lần hai báo lỗi đúng.
Trang quản trị: chưa đăng nhập `/config` trả 401, sai mật khẩu 400, đúng mật khẩu 200.

## 2. Lọc ảnh rác (zero-shot)
So ảnh với 8 mô tả «ảnh sản phẩm» và 8 mô tả «ảnh rác» (meme, chụp màn hình, chân dung, phong cảnh, thú cưng,
nhiễu, ảnh trơn, giấy tờ) bằng chính CLIP; p(ảnh sản phẩm) = tổng softmax (nhiệt độ 100) của nhóm sản phẩm.
| Tập | Bị gắn nhãn rác (p < 0.5) |
|---|---|
| 2,000 ảnh Tiki (seed 5) | 0.4% (0.1% ở p < 0.3; 1.1% ở p < 0.7) |
| 5 ảnh rác mẫu (chụp màn hình, nhiễu, màu trơn, hoá đơn, gradient) | 5/5 (p ≤ 0.021) |
| 3 ảnh sản phẩm mẫu (gốc, biến đổi nhẹ, mạnh) | 0/3 |
Ảnh Tiki bị gắn nhầm có lý do dễ hiểu: tấm xốp giả đá (giống ảnh trơn), SIM số (giống nhiễu), ảnh tivi (giống chụp màn hình).
Dùng ngưỡng 0.5 để chặn đề xuất và hiện băng cam «không phải ảnh sản phẩm». Bổ sung cho GĐ 9: nhiễu, màu trơn,
hoá đơn có cos > 0.72 nên không bị bắt là «ảnh lạ», nhưng bị bộ lọc này bắt.

## 3. Sửa lỗi xếp hạng khi chỉ tìm bằng ảnh
Phát hiện khi thử trọn vòng: tìm bằng đúng ảnh của sản phẩm (cos 0.999) mà sản phẩm chỉ đứng hạng 2.
Nguyên nhân: RRF cộng hạng ảnh→ảnh và ảnh→chữ; sản phẩm khá cao ở cả hai nhánh vượt được sản phẩm khớp ảnh nhất.
Sửa: chỉ khi tìm bằng ảnh (không có chữ), kết quả ảnh→ảnh hạng 1 và mọi bản gần trùng (cos ≥ 0.95) đứng đầu;
các hạng sau giữ thứ tự hợp nhất.

| Tìm bằng ảnh (tính cả bản gần trùng) | Hợp nhất GĐ 9: R@1 / R@10 / P@10 lá | Bỏ nhánh ảnh→chữ | **Hợp nhất + ảnh top-1 lên đầu** |
|---|---|---|---|
| Ảnh gốc Tiki (500) | 50.0 / 89.8 / 57.52 | 100 / 100 / 57.04 | **100 / 100 / 58.34** |
| Biến đổi nhẹ (1,000) | 49.0 / 84.4 / 54.22 | 88.9 / 98.1 / 53.45 | **88.9 / 96.6 / 54.99** |
| Biến đổi mạnh (1,000) | 27.7 / 57.0 / 38.66 | 42.7 / 63.7 / 34.37 | **42.7 / 62.5 / 38.83** |

Bỏ hẳn nhánh ảnh→chữ cũng nâng R@1 nhưng làm P@10 cùng danh mục giảm tới 4.3 điểm; cách chọn không làm giảm chỉ số nào.
Truy vấn chữ và ảnh + chữ không đổi.

## 4. Hạn chế
- Nạp lại sau khi duyệt mất ~6 giây (dựng lại BM25 57k tên); với vài chục đề xuất trong buổi demo là chấp nhận được.
- Chỉ thêm được, chưa có nút gỡ sản phẩm đã duyệt (phải sửa tay `data/user_added/products.jsonl` và img/txt.npy).
- Bộ lọc ảnh rác mới thử trên 5 ảnh rác tổng hợp + ảnh meme người dùng thử tay; chưa có tập ảnh rác thật đủ lớn.
- Hàng chờ giới hạn tổng 200, chưa giới hạn theo từng người dùng.
- Sản phẩm đề xuất không có link mua; ảnh hiển thị bằng data URI (~20 KB mỗi sản phẩm trong HTML trả về).
