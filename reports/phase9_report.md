# GĐ 9: Phát hiện ảnh lạ (bước 1 của tính năng "đề xuất sản phẩm mới")

Ngày: 2026-11-04. Mã: `scripts/eval_novelty.py`, `Recommender.novelty()` trong `scripts/recommender.py`, băng thông báo trong `app/app.py`.
Số liệu: `reports/phase9_novelty.json`. Cache: `data/cache/novelty_aug_n1000.npz`.

## 1. Câu hỏi
Khi người dùng tải ảnh lên, độ tương đồng với kho có cho biết "kho chưa có sản phẩm này" không?

## 2. Thiết kế đánh giá
Không có ảnh thật của hàng chưa có trong kho, nên giả lập bằng cách **che bớt chỉ mục**. Lấy 1,000 sản phẩm (seed 42), mỗi sản phẩm xét 4 tình huống:
| Tình huống | Che gì | Ý nghĩa |
|---|---|---|
| có trong kho | không che | ảnh người dùng chụp sản phẩm đang bán |
| SP mới | chính nó + bản gần trùng (cos ảnh > 0.95; 8.5% sản phẩm có ≥ 1 bản) | mẫu mới, loại hàng đã có |
| danh mục mới | cả danh mục lá | loại hàng chưa có |
| ngành mới | cả nhóm ngành gốc | ngành hàng chưa có |

Ảnh người dùng được giả lập bằng biến đổi ảnh Tiki:
- **Nhẹ:** cắt 70–95%, chỉnh sáng/màu, nén JPEG 55–85.
- **Mạnh:** như nhẹ, thêm xoay ±20°, làm mờ, thu nhỏ rồi dán lên nền màu.

## 3. Kết quả
Phân vị của cos top-1:
| | có trong kho (trung vị) | SP mới | danh mục mới | ngành mới |
|---|---|---|---|---|
| Biến đổi nhẹ | 0.850 | 0.765 | 0.725 | 0.673 |
| Biến đổi mạnh | 0.722 | 0.699 | 0.691 | 0.671 |

AUROC phân biệt «có trong kho» với từng tình huống:
| Đặc trưng | Nhẹ: SP mới / DM mới / ngành mới | Mạnh: SP mới / DM mới / ngành mới |
|---|---|---|
| cos top-1 | 0.793 / 0.874 / 0.946 | 0.596 / 0.638 / 0.721 |
| z-score (top-1 so với hạng 10–50) | 0.766 / 0.771 / 0.777 | 0.615 / 0.605 / 0.605 |
| chênh top-1 – top-2 | 0.786 / 0.800 / 0.820 | 0.596 / 0.590 / 0.601 |
| độ thuần danh mục lá trong top-10 | 0.516 / 0.614 / 0.712 | 0.507 / 0.563 / 0.620 |
| logistic cả 5 đặc trưng (5-fold) | 0.854 / 0.906 / 0.957 | 0.636 / 0.667 / 0.743 |

Ngưỡng cos top-1 = 0.72 (5% ảnh nhẹ «có trong kho» bị báo nhầm) bắt được 32.4% SP mới, 47.2% danh mục mới, 75.2% ngành mới (ảnh nhẹ).

Tìm lại đúng sản phẩm từ ảnh biến đổi (tính cả bản gần trùng): nhẹ R@1 88.9 / R@10 98.1; mạnh R@1 42.7 / R@10 64.9.

## 4. Phát hiện
1. Với ảnh gần ảnh studio, cos top-1 phân biệt khá tốt «ngành hàng chưa có» (AUROC 0.95), nhưng yếu với «mẫu mới cùng loại» (0.79).
2. Với ảnh khác nhiều (nền, góc, mờ), mọi độ tương đồng cùng tụt: trung vị của hàng có trong kho (0.72) ngang hàng chưa có (0.67–0.70). **Không thể khẳng định "kho không có" chỉ từ điểm này.**
3. Đặc trưng tương đối (z-score, chênh lệch, độ thuần danh mục) không tốt hơn cos top-1; kết hợp bằng logistic chỉ thêm 0.01–0.06 AUROC. Giữ cos top-1 cho đơn giản và dễ giải thích.
4. Tìm kiếm vẫn chịu được ảnh xấu tốt hơn việc phát hiện: ảnh biến đổi mạnh vẫn tìm đúng sản phẩm trong top-10 ở 64.9% trường hợp.

## 5. Thiết kế đã chọn
Chỉ **gợi ý mềm**, không khẳng định: nếu cos top-1 < 0.72 thì app hiện băng xanh «Ảnh này không giống rõ rệt sản phẩm nào trong kho… có thể kho chưa có sản phẩm này, hoặc ảnh chụp khác nhiều so với ảnh sản phẩm», và vẫn hiện sản phẩm gần nhất. Báo nhầm chấp nhận được vì bước 2 chỉ đưa đề xuất vào hàng chờ có người duyệt, không thêm thẳng vào chỉ mục.

## 6. Hạn chế
- Ảnh người dùng chỉ là biến đổi tổng hợp; chưa có ảnh chụp thật. Nên thử 10–20 ảnh điện thoại trước buổi demo.
- **Ảnh rác không bị bắt chắc chắn:** ảnh nhiễu ngẫu nhiên có cos 0.758 với ảnh «cám cá» nên không bị gắn cờ; ảnh chụp màn hình thì bị gắn cờ (0.516). Hướng xử lý: cổng zero-shot «có phải ảnh sản phẩm không» bằng chính bộ mã hoá chữ của CLIP, dùng để lọc hàng chờ ở bước 2 (chưa làm, chưa đo).
- Một mẫu 1,000, một seed, không có khoảng tin cậy.
