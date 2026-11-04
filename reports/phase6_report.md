# Giai đoạn 6: Hybrid search (BM25 + dense) và cơ chế từ chối ảnh–chữ

## 1. Hybrid search

### Động cơ
Ảnh chuột Logitech M650 do người dùng chụp chỉ ra "chuột Logitech" chứ không ra đúng model M650, dù danh mục có 5 sản phẩm M650. Với truy vấn chữ «chuột logitech signature m650», M650 chỉ đứng hạng 2 sau M840: embedding bắt ngữ nghĩa chứ không khớp từng ký tự của mã model.

### Cách làm
- `scripts/bm25.py`: BM25 trên `tên + thương hiệu`, ma trận thưa (scipy). Tách từ: hạ chữ thường, **bỏ dấu** (đ→d), giữ mã model nguyên và tách thêm ở ranh giới chữ-số (`m650` → `m`, `650`), thêm bigram. Từ điển 305,115 token; dựng ~5 giây; mỗi truy vấn 1–13 ms.
- `scripts/recommender.py`: thêm danh sách xếp hạng BM25 vào RRF cùng các danh sách từ chỉ mục ảnh và chỉ mục text.
- **Trọng số thích ứng** (`bm25_auto_weight`): 6.0 khi truy vấn có chữ số (mã model, dung lượng, đời máy), 2.0 khi thuần chữ.

### Số đo (`scripts/eval_hybrid.py`, `phase6_hybrid*.json`)
| Bộ truy vấn | Dense thuần | Hybrid w=2 | Hybrid w=6 | Thích ứng | BM25 thuần |
|---|---|---|---|---|---|
| Mã model (300), hit@1 | 6.0 | 46.3 | 66.7 | 66.7 | 99.0 |
| Mã model, hit@5 | 13.0 | 76.7 | 93.3 | 93.3 | 99.7 |
| Thông số có đơn vị (≈180), hit@1 | 7.3 | 39.6 | 50.0 | 50.0 | 62.1 |
| Danh mục có dấu, P@10 cùng danh mục lá | 39.47 | 55.5 | 55.73 | 55.4 | n/a |
| Danh mục **không dấu**, P@10 cùng danh mục lá | 10.6 | 52.27 | 53.67 | 52.27 | n/a |

Số truy vấn mã model và thông số nằm trong khoảng 177–187 và 300 giữa các lần chạy do lấy mẫu ngẫu nhiên; các bảng cùng cấu hình cho kết quả sát nhau.

### Phát hiện
1. **Embedding thuần rất kém với mã model và thông số**: hit@1 chỉ 6–7%.
2. **Dense sụp đổ khi gõ không dấu** (P@10: 39.5% → 10.6%); hybrid với BM25 bỏ dấu giữ được 52.3%. Người Việt gõ không dấu rất phổ biến nên đây là cải thiện thực tế.
3. **Trọng số cố định cao làm hỏng truy vấn ngôn ngữ tự nhiên.** Ở w=6, «sách dạy nấu ăn cho người mới bắt đầu» trả toàn sách học tiếng Anh/Hàn «dành cho người mới bắt đầu», vì cụm chức năng khớp từ khoá rất mạnh. Trọng số thích ứng khắc phục phần lớn: hai kết quả đầu bám «nấu ăn», nhưng hạng 3 vẫn là sách tiếng Hàn.

### Hạn chế
- BM25 thuần vẫn tốt hơn hybrid cho mã model (99.0% so với 66.7%) vì RRF pha loãng; không tăng thêm trọng số để tránh làm hỏng truy vấn ngôn ngữ tự nhiên.
- Truy vấn mã model và thông số được sinh từ chính tên sản phẩm nên có lợi cho tìm từ khoá.
- Bộ truy vấn "ngữ nghĩa" dùng tên danh mục, thường xuất hiện ngay trong tên sản phẩm, nên nghiêng về từ khoá; chỉ đủ kết luận hybrid không làm hỏng, chưa đủ kết luận cải thiện ngữ nghĩa nói chung.
- Truy vấn ý định mơ hồ vẫn yếu.

## 2. Cơ chế từ chối khi ảnh và chữ nói về hai thứ khác nhau

### Cách làm
`Recommender.check_consistency`: lấy phân bố nhóm ngành gốc (27 nhóm, qua KG) của top-10 tìm bằng ảnh và của top-10 tìm bằng chữ. Từ chối khi **cả hai bên cùng chắc chắn (≥70% top-10 thuộc một nhóm) và hai nhóm khác nhau**. Chữ chỉ có thuộc tính (màu, size, giá) không chắc về ngành nào nên không bị từ chối.

Lý do không dùng ngưỡng cosine ảnh–chữ đơn giản: AUC cao (0.96–0.998) nhưng chữ «màu nâu» đi với ảnh giày chỉ có cosine 0.108, thấp hơn ngưỡng từ chối, nên người dùng hợp lệ muốn tinh chỉnh sẽ bị từ chối nhầm.

### Số đo (`scripts/eval_mismatch_rule.py`, `phase5_mismatch_rule.json`)
Tỉ lệ bị từ chối (%) theo ngưỡng chắc chắn:
| conf | Hợp lệ (tên đầy đủ / ngắn) | Chỉ thuộc tính | Mâu thuẫn (đầy đủ / ngắn) |
|---|---|---|---|
| 0.5 | 8.2 / 11.7 | 32.7 | 87.3 / 79.2 |
| 0.6 | 4.5 / 7.6 | 20.4 | 76.4 / 70.0 |
| **0.7 (mặc định)** | **1.9 / 4.5** | **4.5** | **65.9 / 58.0** |
| 0.8 | 0.5 / 1.1 | 0.0 | 39.7 / 35.8 |

### Hạn chế
- Bỏ sót khoảng 35–40% ca mâu thuẫn ở ngưỡng 0.7.
- Không bắt mâu thuẫn trong cùng một nhóm ngành gốc (ảnh ốp lưng + chữ «tai nghe bluetooth» đều thuộc «Thiết Bị Số - Phụ Kiện Số» nên được chấp nhận).
- Cặp mâu thuẫn trong bài đo được tạo ngẫu nhiên giữa hai nhóm ngành khác nhau; các ca khó thực tế có thể cho tỉ lệ khác.
- Đã thử trên một ảnh chuột thật do người dùng chụp: «nón bảo hiểm» bị từ chối đúng. Đây mới là một ví dụ, chưa phải số đo.
