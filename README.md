# ViSeek: Gợi ý mua hàng đa phương thức tiếng Việt

Tìm và tư vấn sản phẩm bằng **câu tiếng Việt và/hoặc ảnh** trên **57.031 sản phẩm Tiki**. Hệ thống chạy **hoàn toàn cục bộ trên CPU**, không dịch sang tiếng Anh và không gọi API ngoài.

Phần Deep Learning chính là **tinh chỉnh nhánh chữ của CLIP đa ngôn ngữ (LAION XLM-RoBERTa ViT-B/32) theo kiểu LiT**: khoá nhánh ảnh, chỉ huấn luyện phần trên của bộ mã hoá chữ. Kết hợp thêm truy xuất lai (vector + BM25), đồ thị tri thức sản phẩm và một LLM cục bộ nhỏ để viết lời tư vấn.

> Đồ án môn Deep Learning cho Khoa học Dữ liệu, Trường ĐH Công nghệ Thông tin (UIT), ĐHQG-HCM.
> Báo cáo đầy đủ (IEEEtran): [`report/main.pdf`](report/main.pdf).

<img src="report/figures/demo_ket_qua.jpg" alt="Một kết quả gợi ý kèm lý do lấy từ đồ thị tri thức" width="560">

## Kết quả chính

**Tinh chỉnh bộ mã hoá chữ.** Kết quả trên tập test 5.000 sản phẩm, tìm ảnh bằng tên sản phẩm. Tập test được chia theo nhóm gần trùng để tránh rò rỉ.

| Cấu hình | R@1 (có dấu) | R@1 (bỏ dấu) |
|---|---:|---:|
| Zero-shot (LAION XLM-R gốc) | 38,78 | 23,84 |
| Chỉ huấn luyện lớp chiếu | 47,56 | – |
| 4 layer cuối, negative trong batch | 49,48 | – |
| 4 layer cuối, hard negative theo đồ thị tri thức | 49,80 | – |
| **4 layer cuối, negative = toàn bộ 50k ảnh train** | **53,80** | **39,94** |

- Với cấu hình tốt nhất, McNemar so với zero-shot cho p = 1,8·10⁻¹⁰⁹. Trên toàn bộ kho 57k, R@10 tăng từ 42,42 lên 61,02.
- Hard negative lấy từ đồ thị tri thức **không** tốt hơn negative trong batch (p = 0,54).
- Ở mức toàn hệ thống, khi đã có BM25 và đồ thị tri thức, tinh chỉnh gần như không đổi độ chính xác theo danh mục: P@10 là 55,40 so với 55,43. Lợi ích thể hiện rõ ở các câu mô tả nhu cầu như "tai nghe chống ồn" hay "áo khoác ấm cho mùa đông". Chi tiết ở [`reports/ft_report.md`](reports/ft_report.md) và [`reports/v3_report.md`](reports/v3_report.md).

**Các thành phần khác**

| Thành phần | Kết quả |
|---|---|
| Chọn encoder (chữ→ảnh R@1, 5.000 ứng viên) | LAION XLM-R 38,74 · CLIP gốc 6,64 · CLIP multilingual 7,28 |
| Truy xuất lai BM25 + vector (RRF) | tìm theo mã model hit@1: 6,0 → 67,0; gõ không dấu P@10: 10,6 → 52,3 |
| Luật mã model / thông số ("M650", "5 lít") | mã model hit@1: 67,0 → 99,7; thông số: 49,2 → 86,3 |
| Đồ thị tri thức xếp lại | top-10 đúng danh mục lá: 30,80 → 39,47 (chữ), 47,88 → 53,92 (ảnh) |
| Từ chối khi ảnh và chữ mâu thuẫn | bắt 65,9% cặp mâu thuẫn, từ chối nhầm 1,9% |
| Độ trễ tìm kiếm (CPU) | khoảng 40–110 ms mỗi truy vấn |

## Kiến trúc

```
Ngoại tuyến:  cào Tiki → làm sạch (57.031 sp) → tinh chỉnh nhánh chữ (LiT)
              → FAISS (ảnh, tên) + BM25 → đồ thị tri thức (225.744 bộ ba)

Trực tuyến:   câu hỏi + ảnh (tuỳ chọn)
              → kiểm tra ảnh–chữ có mâu thuẫn không (qua đồ thị tri thức) → từ chối kèm giải thích
              → truy xuất lai (vector + BM25, RRF) → xếp lại theo đồ thị + luật mã/thông số
              → danh sách gợi ý + lời tư vấn (Gemma 4 E2B chạy cục bộ)
```

| Thành phần | Mã nguồn |
|---|---|
| Lõi tìm kiếm, gợi ý | [`scripts/recommender.py`](scripts/recommender.py) |
| Tinh chỉnh (chia tập, cache, huấn luyện, đánh giá) | [`scripts/ft_*.py`](scripts/), [`scripts/ft_ablation.sh`](scripts/ft_ablation.sh) |
| Đồ thị tri thức | [`scripts/kg.py`](scripts/kg.py) |
| BM25 tiếng Việt (bỏ dấu, tách mã model) | [`scripts/bm25.py`](scripts/bm25.py), [`scripts/query_parse.py`](scripts/query_parse.py) |
| Tư vấn bằng LLM cục bộ | [`scripts/advisor.py`](scripts/advisor.py) |
| Web app (FastAPI + React/Tailwind) | [`web/server.py`](web/server.py), [`web/frontend/`](web/frontend/) |
| Demo Gradio (dự phòng) | [`app/app.py`](app/app.py) |
| Báo cáo đo đạc từng bước | [`reports/`](reports/) |

## Cài đặt

Yêu cầu: Python 3.14 (đã thử trên Windows 11, CPU Ryzen 7 8845H, không có GPU), Node.js 20+ để dựng giao diện. Muốn dùng phần tư vấn thì cần thêm [LM Studio](https://lmstudio.ai).

```bash
pip install -r requirements.txt
cd web/frontend && npm install && npm run build && cd ../..
```

**Dữ liệu, chỉ mục và checkpoint không có trong repo** vì tổng dung lượng vài GB. Có thể dựng lại từ đầu theo các bước dưới đây, chạy từ thư mục gốc:

```bash
# 1. Dữ liệu
python scripts/crawl_tiki.py --target 60000 --workers 5   # -> data/tiki_products_60k.jsonl
python scripts/clean_tiki.py                              # loại trùng -> data/processed/tiki_clean.jsonl
python scripts/download_images.py                         # ảnh 280x280 -> data/images/
python scripts/validate_dataset.py                        # -> data/processed/tiki_final.jsonl
python scripts/fetch_category_names.py                    # cây danh mục -> data/kg/categories.json

# 2. Chỉ mục và đồ thị tri thức
python -X utf8 scripts/build_index.py                     # embedding LAION XLM-R + FAISS (~40 phút CPU)
python -X utf8 scripts/kg.py

# 3. Tinh chỉnh (tuỳ chọn; ~1 giờ mỗi cấu hình trên CPU)
python -X utf8 scripts/ft_split.py                        # chia train/val/test theo nhóm
python -X utf8 scripts/ft_cache.py --start 8              # cache hidden state layer 8 (~28 phút, 4,9 GB)
bash scripts/ft_ablation.sh                               # 4 cấu hình: train + đánh giá test
python -X utf8 scripts/ft_compare.py                      # bảng kết quả + McNemar
python -X utf8 scripts/ft_build_index.py --runs gallery_l4 kg_l4
```

## Chạy

```bash
# (tuỳ chọn) LLM cho phần tư vấn: mở LM Studio, bật server ở cổng 1234
lms load google/gemma-4-e2b --context-length 4096

python -X utf8 web/server.py        # nạp khoảng 1 phút -> http://127.0.0.1:8000
```

- Ở đầu trang có thể chọn bộ mã hoá chữ: **Gốc** (zero-shot), **Fine-tune** (mặc định) hoặc **Fine-tune + KG**.
- Biến môi trường:
  - `PORT`, `HOST`: dùng `0.0.0.0` để điện thoại cùng mạng truy cập được.
  - `VISEEK_TEXT_MODEL`: chọn model mặc định, một trong `ft`, `ft_kg`, `goc`.
  - `ADVISOR_FREE=0`: chỉ cho dùng các câu tư vấn mẫu.
- Tài liệu API ở `/api/docs`.
- Server dùng khoảng 3,4 GB RAM. Gemma 4 E2B dùng thêm khoảng 4,4 GB.

## Hạn chế

- Chưa loại trừ được khả năng dữ liệu tiền huấn luyện LAION-5B đã chứa một phần ảnh Tiki.
- Ảnh kèm câu chỉ nêu thuộc tính (ví dụ ảnh giày + "màu đen") đôi khi bị hiểu sai ý.
- Mỗi cấu hình tinh chỉnh mới chạy một seed. Checkpoint được chọn theo tập val 2.000 sản phẩm.
- Lời tư vấn mất 8–16 giây cho mỗi câu mới trên CPU. Chất lượng lời tư vấn mới được kiểm tra thủ công.

## Tài liệu tham khảo chính

LiT (Zhai và cộng sự, CVPR 2022) · CLIP (Radford và cộng sự, ICML 2021) · LAION-5B (Schuhmann và cộng sự, NeurIPS 2022) · XLM-R (Conneau và cộng sự, ACL 2020) · OpenCLIP · FAISS · RRF (Cormack và cộng sự, SIGIR 2009). Danh sách đầy đủ ở [`report/references.bib`](report/references.bib).

## Tác giả

Vũ Thiên An, Khoa học Dữ liệu, UIT (khoá 2024–2028).
