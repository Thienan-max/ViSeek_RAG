# ViSeek: Gợi ý mua hàng đa phương thức tiếng Việt

Tìm và tư vấn sản phẩm bằng **câu tiếng Việt và/hoặc ảnh** trên **57.031 sản phẩm Tiki**. Hệ thống chạy được hoàn toàn cục bộ trên CPU; riêng phần tư vấn có thể dùng LLM qua API nếu muốn.

Phần Deep Learning có hai bước:
1. So sánh công bằng 5 bộ mã hoá ảnh–chữ: CLIP, CLIP + dịch, LAION XLM-R, SigLIP 2 và ViSigLIP-OT.
2. Tinh chỉnh nhánh chữ kiểu **LiT** cho LAION và SigLIP 2 theo cùng một công thức.

Hệ thống còn kết hợp BM25, đồ thị tri thức và một LLM nhỏ để viết lời tư vấn.

> Đồ án môn Deep Learning cho Khoa học Dữ liệu, UIT (ĐHQG-HCM).

<img src="assets/demo_ket_qua.jpg" alt="Một kết quả gợi ý kèm lý do lấy từ đồ thị tri thức" width="560">

## Kết quả

Tìm ảnh bằng tên sản phẩm, R@1 (%), trên tập test 5.000 sản phẩm chia theo nhóm gần trùng:

| Bộ mã hoá | Kho 5k | Kho 57k |
|---|---:|---:|
| CLIP ViT-B/32 | 6,18 | 2,08 |
| CLIP + dịch sang tiếng Anh | 20,08 | 6,78 |
| LAION XLM-R | 38,78 | 15,40 |
| SigLIP 2 ViT-B/16 | 56,46 | 28,42 |
| LAION XLM-R + LiT | 53,18 | 24,29 |
| **SigLIP 2 + LiT** | **70,71** | **39,24** |

Hai dòng LiT là trung bình 3 seed.

- **Đánh giá trong toàn hệ thống:** khi dùng SigLIP 2 + LiT thay cho LAION + LiT, tỉ lệ tìm đúng sản phẩm theo tên (hit@1) tăng từ **89,0 lên 95,5**.
- **Các thành phần khác:** truy xuất lai BM25 + vector nâng hit@1 khi tìm theo mã model từ 6,0 lên 67,0.
- **Trợ lý chỉ tư vấn mua sắm:** với 26 câu cố nhờ việc khác (viết code, làm thơ, dịch…), số câu lọt giảm từ 11/18 xuống **0/26**; 10/10 câu hỏi mua sắm bình thường không bị chặn nhầm.

Chi tiết và kiểm định thống kê ở [`reports/`](reports/), xem từ [`reports/v4/eval.md`](reports/v4/eval.md).

## Kiến trúc

```
câu hỏi + ảnh (tuỳ chọn)
  → mã hoá: chữ bằng SigLIP 2 · FT, ảnh bằng LAION · FT
  → truy xuất lai (FAISS + BM25, RRF) → xếp lại theo đồ thị tri thức
  → danh sách gợi ý + lời tư vấn (Gemma 4 E2B qua LM Studio, hoặc LLM qua API)
```

Trong phần tư vấn, LLM đọc câu hỏi chỉ được trả JSON theo schema cố định, còn LLM viết lời tư vấn không thấy câu gốc. Nhờ vậy, lệnh cài trong câu hỏi không điều khiển được câu trả lời.

Mã chính:
- [`scripts/recommender.py`](scripts/recommender.py): tìm kiếm và gợi ý.
- [`scripts/advisor.py`](scripts/advisor.py): tư vấn.
- [`kaggle/`](kaggle/): so sánh bộ mã hoá và tinh chỉnh trên GPU.
- [`web/`](web/): FastAPI + React.

## Chạy thử

Yêu cầu: Python 3.14, Node.js 20+, và [LM Studio](https://lmstudio.ai) nếu muốn có lời tư vấn.

```bash
pip install -r requirements.txt
cd web/frontend && npm install && npm run build && cd ../..

lms load google/gemma-4-e2b --context-length 4096   # tuỳ chọn
python -X utf8 web/server.py                        # http://127.0.0.1:8000
```

Muốn dùng LLM qua API kiểu OpenAI thay cho LM Studio thì đặt `LLM_API_KEY`, `LLM_URL` và `LLM_MODEL` trước khi chạy server.

Dữ liệu, chỉ mục và checkpoint (vài GB) **không có trong repo**. Có thể dựng lại theo thứ tự:
1. Lấy dữ liệu: `crawl_tiki.py` → `clean_tiki.py` → `download_images.py` → `validate_dataset.py`.
2. Dựng chỉ mục và đồ thị tri thức: `build_index.py` → `kg.py`.
3. (Tuỳ chọn) Tinh chỉnh SigLIP 2:
   - chạy `kaggle/v4_finetune.ipynb` trên GPU;
   - sau đó chạy `scripts/v4_build_siglip2_index.py`.

   Nếu bỏ qua bước này, app tự dùng LAION.

Server cần khoảng 5 GB RAM, Gemma cần thêm khoảng 4,4 GB.

## Hạn chế

- Chưa loại trừ được khả năng dữ liệu tiền huấn luyện của LAION và SigLIP 2 đã có ảnh Tiki.
- Lời tư vấn mất 8–16 giây cho mỗi câu trên CPU.

## Tác giả

Vũ Thiên An, Khoa học Dữ liệu, UIT (khoá 2024–2028).
