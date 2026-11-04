# Giai đoạn 4: KG mức A và gợi ý mua hàng (mẫu câu cố định)

## 1. Đã làm
| Thành phần | File | Ghi chú |
|---|---|---|
| Lấy tên category cha | `scripts/fetch_category_names.py` | 713 id gọi `api.tiki.vn/v2/categories/{id}`, ~0.25s/lần, có cache |
| KG mức A | `scripts/kg.py` | 57,031 sản phẩm; 3,163 category (đều có tên, độ sâu 2–6); 27 nhóm gốc; 4,124 thương hiệu; 2,550 gian hàng; 225,744 bộ ba (`data/kg/triples.tsv`) |
| Truy xuất + gợi ý | `scripts/recommender.py` | Text và/hoặc ảnh, FAISS Flat, câu giải thích theo mẫu cố định, không API ngoài |
| Tinh chỉnh | `scripts/tune_recommender.py`, `scripts/tune_protect.py` | Kết quả ở `phase4_tuning.json`, `phase4_protect.json` |

Quan hệ trong KG: sản phẩm→danh mục lá, danh mục→danh mục cha, sản phẩm→thương hiệu (bỏ "No Brand"), sản phẩm→gian hàng, sản phẩm→xuất xứ.

## 2. Cách recommender hoạt động
1. Mã hoá text và/hoặc ảnh bằng LAION XLM-R.
2. Tìm trong chỉ mục ảnh và chỉ mục text (Flat), gộp bằng Reciprocal Rank Fusion. Khi có cả ảnh lẫn chữ, dùng vector truy vấn kết hợp `chuẩn hoá(ảnh + chữ)`.
3. Điều chỉnh bằng KG: sản phẩm cùng danh mục lá / cùng nhóm gốc với đa số top-20 được cộng điểm (`lam=2`, `mu=1`). **3 kết quả đầu được bảo vệ**, KG không được đẩy chúng xuống.
4. Sinh gợi ý theo mẫu: nhãn («Phù hợp nhất», «Giá thấp nhất», «Bán chạy nhất» khi ≥50 lượt bán, «Đánh giá cao nhất» khi ≥4.5★ và ≥10 đánh giá), lý do, và «Có thể bạn cũng quan tâm» lấy từ KG (cùng danh mục, rồi cùng thương hiệu). Mỗi nhãn và lý do chỉ xuất hiện khi dữ liệu thực sự có.

Một truy vấn mất khoảng 50 ms (đo trên CPU, đã gồm mã hoá).

## 3. Số đo
Bài kiểm tra thay thế (không có tập truy vấn gán nhãn thật): P@10 = tỉ lệ top-10 cùng danh mục với truy vấn. Truy vấn text là tên category (300 category), truy vấn ảnh là ảnh của 1,000 sản phẩm (loại chính nó). Cột «lá» là cùng danh mục chi tiết, «nhóm» là cùng nhóm gốc (27 nhóm).

| Cấu hình | Text lá / nhóm | Ảnh lá / nhóm |
|---|---|---|
| Chỉ mục đơn (t2i hoặc i2i) | 27.03 / 67.97 | 44.42 / 81.25 |
| Gộp hai chỉ mục (RRF) | 30.80 / 69.43 | 47.88 / 83.17 |
| + KG (lam=2, mu=1, protect=0) | 40.37 / 78.57 | 54.49 / 87.93 |
| **+ KG, protect=3 (mặc định)** | **39.47 / 77.73** | **53.92 / 87.57** |
| + KG, protect=5 | 38.67 / 76.37 | 52.99 / 86.87 |

Lưu ý khi đọc: chỉ số đo độ đồng nhất danh mục nên tự nhiên thưởng cho phương pháp "dồn về số đông". Nhãn category của Tiki còn nhiễu.

## 4. Lỗi thiết kế đã phát hiện và sửa
Khi thử ảnh một đôi giày boots, bản KG đầu tiên **đẩy chính sản phẩm gần nhất** (`SUNPOLO BOOT01`, boots cùng hãng) ra khỏi top 8, vì 7 đôi giày tây cùng hãng chiếm đa số. Điểm trung bình vẫn tăng nên chỉ số không phát hiện được. Cách sửa là tham số `protect=3`; sau sửa, `BOOT01` trở lại vị trí 1. Chi phí khoảng 0.6–0.9 điểm P@10.

Bản đầu cũng gộp ảnh và chữ bằng RRF, khiến chữ «màu nâu» không đổi kết quả nào; đã thay bằng vector truy vấn kết hợp.

## 5. Hạn chế đã quan sát (chưa giải quyết)
- **Thông số số học không được tôn trọng:** truy vấn «nồi chiên không dầu 5 lít» trả cả nồi 8L và 6.2L. Encoder kiểu CLIP bắt tốt loại sản phẩm nhưng yếu với con số.
- **Truy vấn ý định, ngôn ngữ tự nhiên cho kết quả yếu:** «sách dạy nấu ăn cho người mới bắt đầu» trả sách dinh dưỡng, y học lên đầu; sách nấu ăn đúng nghĩa chỉ ở vị trí 5. «Quà sinh nhật cho bé gái 5 tuổi» lẫn cả sách và voucher. Việc viết lại truy vấn thành từ khoá bằng LLM local có thể cải thiện (hướng làm sau).
- **Truy vấn nhiều thuộc tính** (ví dụ «boots nam da bò») bị cụm thuộc tính mạnh kéo lệch: «da bò» kéo cả giày tây lẫn boots.
- **Nhiễu dữ liệu:** có sản phẩm bị gắn sai danh mục (muỗng cà phê trong «Giày boots nam»), và các mục không phải hàng hoá như voucher.
- **Chưa có đánh giá bởi người dùng thật** và chưa có tập truy vấn thật có gán nhãn.
