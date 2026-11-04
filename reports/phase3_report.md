# Giai đoạn 3: Dựng FAISS và benchmark (Tiki, tiếng Việt)

## 1. Thiết lập
| Mục | Giá trị |
|---|---|
| Dữ liệu | `tiki_final.jsonl`, 57,031 sản phẩm, ảnh 280×280, ảnh trùng byte đã loại |
| Truy vấn | Tên sản phẩm tiếng Việt nguyên văn, không dịch |
| Mẫu đánh giá | 5,000 sản phẩm, `RandomState(42)`; mỗi truy vấn đúng 1 đáp án |
| Model chính | LAION CLIP XLM-RoBERTa-base (`xlm-roberta-base-ViT-B-32`, `laion5b_s13b_b90k`), vector 512 chiều |
| Phần cứng | CPU Ryzen 7 8845H, fp32. Dựng embedding 57,031 sản phẩm mất 38.5 phút |
| Script | `build_index.py`, `benchmark_index.py`, `eval_screening.py` |

## 2. So sánh 4 model (5,000 ứng viên)

Text → Ảnh:
| Model | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| FashionKLIP-Base (EN) | 3.86 | 9.44 | 12.78 | 0.070 |
| CLIP ViT-B/32 gốc (EN) | 6.64 | 13.06 | 17.50 | 0.103 |
| `clip-ViT-B-32-multilingual-v1` | 7.28 | 15.74 | 20.38 | 0.119 |
| **LAION XLM-R** | **38.74** | **66.12** | **75.58** | **0.511** |

Ảnh → Text:
| Model | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| FashionKLIP-Base (EN) | 4.96 | 10.66 | 13.98 | 0.082 |
| CLIP ViT-B/32 gốc (EN) | 10.70 | 21.64 | 26.74 | 0.163 |
| `clip-ViT-B-32-multilingual-v1` | 6.82 | 15.00 | 20.20 | 0.114 |
| **LAION XLM-R** | **46.84** | **75.68** | **83.90** | **0.597** |

LAION đạt R@1 text→ảnh gấp khoảng 5.3 lần model đứng thứ hai và 5.8 lần CLIP gốc.
Kết quả nhất quán với giai đoạn 2 (N=2,000); số tuyệt đối giảm khi số ứng viên tăng.
FashionKLIP thấp nhất ở cả hai chiều, đúng với việc nó là model tiếng Anh chuyên thời trang.

## 3. LAION trên toàn danh mục 57,031 sản phẩm

Đáp án chính xác (text → ảnh, tìm kiếm Flat): R@1 15.82%, R@5 33.08%, R@10 42.24%, MRR@10 0.234.

Độ liên quan theo ngành hàng (5,000 truy vấn, top-10):
| Kiểu truy vấn | Cùng category lá | Cùng nhóm cấp 2 (27 nhóm) |
|---|---|---|
| Gõ chữ → ảnh | 42.95% | 77.91% |
| Gửi ảnh → ảnh tương tự (loại chính nó) | 44.13% | 80.54% |
| Gửi ảnh → tên sản phẩm | 46.52% | 80.48% |

Lưu ý: chỉ số "đúng chính xác sản phẩm" khắc nghiệt với thương mại điện tử vì có nhiều sản phẩm gần giống nhau. Nhãn category của Tiki có nhiễu (ví dụ bồn cầu nằm trong nhóm giày), nên P@10 theo ngành hàng có thể thấp hơn thực tế.

## 4. FAISS
| Cấu hình | Độ trễ / truy vấn | Trùng top-10 với Flat (text→ảnh) | Trùng top-10 với Flat (ảnh→ảnh) |
|---|---|---|---|
| Flat (chính xác) | 2.58 ms | 100% | 100% |
| HNSW, M=32, efSearch=64 | 0.31–0.45 ms | 93.8–94.1% | 99.5% |
| HNSW efSearch=128 | 0.73–0.91 ms | 97.2% | 99.7% |
| HNSW efSearch=256 | 1.43–1.74 ms | 98.9% | 99.9% |
| HNSW efSearch=512 | 2.94–3.09 ms | 99.5% | 99.9% |

Với truy vấn text, HNSW kém chính xác hơn với truy vấn ảnh. Giả thuyết: đồ thị được dựng từ vector ảnh còn vector text nằm lệch chỗ (khoảng cách giữa hai modality); chưa kiểm chứng.
**Kết luận: dùng Flat ở quy mô 57k**, vì nhanh chỉ 2.58 ms mà chính xác 100%; HNSW không có lợi thế khi đã tăng efSearch đủ cho độ chính xác tương đương.

## 5. Hạn chế
- Một mẫu 5,000, một seed, không có khoảng tin cậy.
- Chưa loại trừ được LAION đã thấy dữ liệu Tiki khi huấn luyện (xem `phase2_report.md`, mục 4).
- Các baseline chỉ chạy trên 5,000 ứng viên, không chạy toàn danh mục 57k.
- Nhãn category dùng để đo độ liên quan có nhiễu.
- Chưa có đánh giá bởi người dùng thật cho chất lượng danh sách gợi ý.
