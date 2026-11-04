# Giai đoạn 2: Sàng lọc encoder cho truy vấn tiếng Việt (Tiki)

## 1. Thiết lập
| Mục | Giá trị |
|---|---|
| Dữ liệu | `data/processed/tiki_final.jsonl` (57,031 sản phẩm, ảnh trùng byte đã loại) |
| Mẫu | 2,000 sản phẩm, `RandomState(42)`; mỗi truy vấn có đúng 1 đáp án trong 2,000 ứng viên |
| Truy vấn | Tên sản phẩm tiếng Việt (`name`), nguyên văn, không dịch |
| Phần cứng | CPU Ryzen 7 8845H, fp32 |
| Script | `scripts/eval_screening.py`, `scripts/analyze_screening.py` |

Số liệu thô: `reports/phase2_screening.json`, `reports/phase2_analysis.json`.
**Lưu ý:** 2,000 ứng viên khác 5,000 ở benchmark Amazon lần 1, nên không so trực tiếp con số tuyệt đối giữa hai báo cáo.

## 2. Kết quả chính (tên sản phẩm → ảnh)

| Model | R@1 | R@5 | R@10 | MRR | Encode 1 câu (CPU) |
|---|---|---|---|---|---|
| CLIP ViT-B/32 gốc (EN) | 10.00 | 18.80 | 23.50 | 0.147 | 59 ms |
| FashionKLIP-Base (EN) | 5.95 | 13.75 | 18.25 | 0.104 | 51 ms |
| `clip-ViT-B-32-multilingual-v1` | 11.50 | 21.85 | 28.45 | 0.173 | 37 ms |
| **LAION CLIP XLM-RoBERTa-base** | **50.55** | **76.85** | **85.60** | **0.625** | 95 ms |

Chiều ảnh → tên: LAION R@1 60.05, `clip-…-multilingual-v1` 10.50, CLIP 15.60, FashionKLIP 7.25.

## 3. Ảnh hưởng của giới hạn token (77)

| Model | Tokenizer | Trung vị token/tên | Bị cắt |
|---|---|---|---|
| CLIP / FashionKLIP | BPE tiếng Anh | 48 | 16.6% (giới hạn 77) |
| `clip-…-multilingual-v1` | DistilBERT đa ngôn ngữ | 29 | 0% (giới hạn 128) |
| LAION XLM-R | SentencePiece đa ngôn ngữ | 26 | 0.8% (giới hạn 77) |

Với CLIP gốc, nhóm tên bị cắt có R@1 5.42% so với 10.91% ở nhóm không bị cắt (FashionKLIP: 2.11% so với 6.71%). Hai nhóm khác nhau về độ dài và độ khó nên đây chỉ là gợi ý, không phải bằng chứng nhân quả.
Tokenizer tiếng Anh cần gần gấp đôi số token so với tokenizer đa ngôn ngữ cho cùng một tên tiếng Việt.

## 4. Kiểm tra khả năng "nhớ thuộc lòng"
LAION-5B được cào từ web, có thể đã chứa chính ảnh và tên sản phẩm Tiki. Để kiểm tra, mình thay tên đầy đủ bằng **tên ngành hàng ngắn** (141 ngành, ≥4 sản phẩm trong mẫu) và đo R-precision (mức ngẫu nhiên ≈ 0.4%):

| Model | R-precision truy vấn theo ngành hàng |
|---|---|
| FashionKLIP | 2.93% |
| CLIP gốc | 3.18% |
| `clip-…-multilingual-v1` | 7.96% |
| **LAION XLM-R** | **34.88%** |

LAION vẫn dẫn rất xa trên truy vấn ngắn mà không có "cặp tên–ảnh nguyên văn" để nhớ, nên lợi thế của nó không chỉ đến từ việc thuộc lòng. Tuy nhiên **không loại trừ được hoàn toàn** việc LAION đã thấy dữ liệu Tiki khi huấn luyện, vì không có cách kiểm chứng trực tiếp.

## 5. Kết luận
1. **LAION XLM-R là ứng viên chính** cho truy xuất tiếng Việt. Nó vượt mọi model còn lại gấp 4–5 lần về R@1.
2. Hai baseline tiếng Anh (CLIP, FashionKLIP) kém đúng như dự đoán. FashionKLIP thấp hơn CLIP trên cả tác vụ tiếng Việt.
3. `clip-ViT-B-32-multilingual-v1` chỉ nhỉnh hơn CLIP gốc rất ít (R@1 11.5% so với 10.0%), dù đã hỗ trợ tiếng Việt. Mình chưa tìm được nguyên nhân chắc chắn; có thể do nó chưng cất về không gian của CLIP tiếng Anh nên giữ giới hạn chất lượng của CLIP trên ảnh.
4. Giấy phép: LAION XLM-R theo trang model là MIT. Jina-CLIP-v2 là CC BY-NC 4.0 (phi thương mại).

## 6. Hạn chế
- Một mẫu 2,000, một seed, không có khoảng tin cậy.
- Mới đo text→ảnh và ảnh→text; chưa đo theo từng ngành hàng.
- Jina-CLIP-v2 và SigLIP 2 chưa được đo (nặng cho CPU; SigLIP 2 chưa xác nhận hỗ trợ tiếng Việt).
- Số ngành hàng dùng cho kiểm tra "nhớ thuộc lòng" là 141 trên 1,003 sản phẩm, chỉ là một lát cắt nhỏ.
