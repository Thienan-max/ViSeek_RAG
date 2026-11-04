# GĐ 8: Xếp lại hạng theo mã model và thông số (A2, A3)

Ngày: 2026-11-04. Mã: `scripts/query_parse.py` (mới), `scripts/recommender.py` (`promote_codes`, `rerank_specs`), `scripts/bm25.py` (`score_docs`).
Đánh giá: `python -X utf8 scripts/eval_hybrid.py rerank` → `reports/phase8_rerank.json`. Cùng bộ truy vấn với GĐ 6 (tất định, seed 11/0).

## 1. Vấn đề
- **Mã model (A3):** hybrid hit@1 67.0% trong khi BM25 thuần đạt 99.0%. RRF cộng điểm theo hạng nên tín hiệu "khớp chính xác mã" của BM25 bị dense pha loãng.
- **Thông số (A2):** «nồi chiên không dầu 5 lít» trả nồi 10L, 7L, 6.2L trong top-5. Encoder kiểu CLIP không phân biệt con số.

## 2. Cách làm (luật, không học máy, chạy sau bước KG)
**A3, đẩy mã model lên đầu.** Mã model = token vừa có chữ vừa có số, dài ≥ 3, không phải thông số có đơn vị (`m650`, `1000xm5`, `rtx4060`). Chỉ dùng mã xuất hiện ở ≤ 100 sản phẩm. Mọi sản phẩm chứa mã (lấy từ cột ma trận BM25, kể cả ngoài nhóm ứng viên) được đưa lên đầu. Thứ tự giữa chúng: số mã khớp → điểm BM25 cả câu → thứ tự hybrid.

**A2, xếp tầng theo thông số.** Tách «số + đơn vị» (ml/l/lít, g/kg, GB/TB, mAh, W, V, Hz, MP, inch, mm/cm/m), quy đổi về đơn vị gốc (5,5 lít = 5500 ml). Mỗi ứng viên được xếp vào tầng: khớp (lệch ≤ 1%) > gần đúng (≤ 20%) > không ghi thông số > lệch xa. Thứ tự hybrid giữ nguyên trong mỗi tầng.
**Chốt chặn danh mục:** chỉ đổi chỗ giữa các sản phẩm thuộc danh mục lá đã có trong top-10 ban đầu; sản phẩm danh mục khác đứng yên.

## 3. Kết quả
| Bộ truy vấn | Chỉ số | Hybrid GĐ 6 | + mã model | + thông số (không chốt) | + thông số (có chốt) | Cả hai (mặc định) | BM25 thuần |
|---|---|---|---|---|---|---|---|
| Mã model (300) | hit@1 | 67.0 | **99.7** | 67.3 | 67.0 | **99.7** | 99.0 |
| | MRR@10 | 0.777 | 0.997 | 0.780 | 0.777 | 0.997 | 0.994 |
| Thông số (183) | hit@1 | 49.2 | 49.2 | 92.9 | 86.3 | **86.3** | 63.9 |
| | P@10 đúng thông số | 34.54 | 34.54 | 68.74 | 45.41 | 45.41 | 37.05 |
| | P@10 cùng danh mục lá | 66.94 | 66.94 | **48.74** | 65.63 | 65.63 | 65.63 |
| Ngữ nghĩa có dấu (300) | P@10 lá | 55.40 | 55.40 | 55.40 | 55.40 | 55.40 | 53.40 |
| Ngữ nghĩa không dấu (300) | P@10 lá | 52.27 | 52.27 | 52.27 | 52.27 | 52.27 | 53.40 |

Độ trễ thêm: ~5–8 ms/truy vấn (đo trên 6 truy vấn mẫu, Ryzen 7 8845H).

## 4. Phát hiện
1. Bước mã model nâng hit@1 từ 67.0 lên 99.7, vượt cả BM25 thuần (99.0), mà không làm đổi truy vấn ngữ nghĩa nào.
2. Xếp tầng thông số **không có chốt danh mục là sai**: hit@1 lên 92.9 nhưng P@10 cùng danh mục tụt 66.9 → 48.7, vì sản phẩm ngành khác có cùng «5L» (bình nước, thùng sơn) bị kéo lên. Có chốt: P@10 danh mục chỉ giảm 1.3 điểm, hit@1 vẫn tăng 49.2 → 86.3.
3. Tầng «gần đúng» thêm sau khi xem kết quả thật: không có nó, nồi 5.5L bị đẩy xuống dưới những nồi không ghi dung tích. Thay đổi này không làm đổi số liệu ở bảng.

Ví dụ «nồi chiên không dầu 5 lít», top-5 trước: 5L, 10L, 5.5L, 7L, 6.2L → sau: 5L, 5.5L, 6.2L, 6.2L, 5.5L.

## 5. Hạn chế
- Truy vấn mã model và thông số được sinh từ chính tên sản phẩm, nên con số 99.7 là trường hợp thuận lợi (người dùng gõ đúng mã như trên Tiki). Gõ tách mã («m 650») hoặc sai một ký tự thì không được đẩy lên.
- Mã trùng giữa các dòng (WH-1000XM5 và WF-1000XM5 cùng chứa `1000xm5`) vẫn được đẩy lên cùng nhau; điểm BM25 chỉ giúp xếp đúng thứ tự giữa chúng.
- Thông số chỉ đọc từ **tên** sản phẩm; sản phẩm không ghi dung tích trong tên rơi vào tầng «không biết».
- «5G» (mạng) bị hiểu thành 5 gam. Vô hại với điện thoại (khớp đúng điện thoại 5G) nhưng là hiểu sai về nghĩa.
- Tiêu chí hit@1 cũ đòi đúng token «5l» trong tên, nên tính «5 Lít» là sai; P@10 đúng thông số dùng bộ parse nên công bằng hơn.
