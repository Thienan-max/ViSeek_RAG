# KẾ HOẠCH LẦN 2: TÌM KIẾM SẢN PHẨM ĐA PHƯƠNG THỨC TIẾNG VIỆT (TIKI)

**Mục tiêu sản phẩm:** một web demo mà người dùng (HR) mở link là dùng được: gõ câu tiếng Việt hoặc tải ảnh lên, nhận về sản phẩm Tiki phù hợp kèm lời tư vấn, **không cần dịch qua LLM** và phản hồi nhanh.

**Khác lần 1:** dữ liệu Tiki tiếng Việt (60,014 sản phẩm) thay Amazon tiếng Anh, bỏ bước dịch bằng Gemini, thêm Knowledge Graph.

---

## 0. Việc đã xong

- [x] Cào dữ liệu: `data/tiki_products_60k.jsonl` (60,014 sản phẩm, id không trùng).
- [x] Kiểm tra benchmark lần 1: phát hiện và sửa lỗi QuickGELU. Số đúng (T2I, N=5000): CLIP R@1 24.88%, FashionKLIP 15.70%. Xem `Do an refactor/reports/benchmark_report.md`.

## 1. Thực trạng dữ liệu (đã đo)

| Mục | Số liệu | Hệ quả |
|---|---|---|
| Tổng sản phẩm | 60,014 | |
| Ảnh trùng | 23 dòng thừa | loại |
| Trùng (tên, seller) | 768 dòng thừa | loại (làm mơ hồ đáp án đúng khi đánh giá) |
| Tên < 15 ký tự | 174 | xem xét loại |
| Tên > 200 ký tự | 448 | cắt (CLIP chỉ nhận 77 token) |
| Thiếu `origin` | 3,321 | giữ, để trống |
| Thiếu brand ("No Brand") | 2,362 | giữ |
| Có rating | 21,764 (36%) | không dùng rating làm tín hiệu chính |
| Category lá | 2,395 (953 có < 5 sp) | gộp lên cấp cha khi làm nhãn hoặc KG |
| Nhiễu nhãn (ước lượng thô, nhóm giày/dép) | ~1.6% | chấp nhận được |
| Ảnh | 100% từ `salt.tikicdn.com`, 280×280 | cần tải về |

## 2. Kiến trúc

```
Query (VN text / ảnh)
   │
   ▼
Encoder đa ngôn ngữ ──► FAISS (top-K) ──► KG expand/lọc ──► LLM tư vấn ──► Gradio/FastAPI
                                         (category, brand,     (Gemini hoặc
                                          seller, is-a)         model local)
```

Phần nặng (embedding, fine-tune) chạy trên Kaggle GPU. Phần phục vụ (FAISS, KG, demo) chạy được trên CPU.

## 3. Giai đoạn

### GĐ 1: Làm sạch dữ liệu + tải ảnh
Chuỗi script (đã viết và thử trên 20 ảnh; kế thừa khung từ `Do an refactor/scripts/`):
1. `clean_tiki.py` (**đã chạy**): loại trùng ảnh/(tên, seller)/tên quá ngắn, làm sạch text giữ tiếng Việt → `data/processed/tiki_clean.jsonl` (59,211 dòng).
2. `download_images.py` (chưa chạy toàn bộ): tải ảnh 280×280 từ CDN, 8 luồng, resume, tự lùi khi gặp 429, lưu JPEG, ghi lỗi vào `download_failed.jsonl`. Chạy thử 20 ảnh: 20/20 thành công, ~48 ảnh/s với 4 luồng.
3. `validate_dataset.py`: phát hiện ảnh thiếu/hỏng/quá nhỏ/trống và **ảnh trùng byte** (khác URL, khác gian hàng); xuất `tiki_final.jsonl`. Không xoá gì.
4. `pack_data.py`: đóng gói zip cho Kaggle và đối chiếu tên file với metadata.

Lưu ý: trong 20 ảnh thử có 2 ảnh trùng byte do các gian hàng khác nhau đăng lại cùng một ảnh. Tỉ lệ trên toàn bộ dữ liệu chưa biết, sẽ có sau khi chạy `validate_dataset.py`.

Tiêu chí xong: số dòng `tiki_final.jsonl` = số ảnh hợp lệ; báo cáo ảnh lỗi và ảnh trùng.

### GĐ 2: Chọn và kiểm chứng model đa ngôn ngữ
- Ứng viên (cần kiểm tra thực tế có hỗ trợ tiếng Việt, đọc model card): `clip-ViT-B-32-multilingual-v1` (sentence-transformers), Jina-CLIP-v2, SigLIP 2.
- Với mỗi model: xác nhận hàm kích hoạt/config, `strict=True` khi nạp trọng số, smoke test 100 mẫu trước khi chạy full.
- Baseline đối chứng: CLIP gốc và FashionKLIP-Base (đều tiếng Anh, dự kiến kém trên tiếng Việt).
- Tiêu chí xong: bảng Recall@1/5/10 + MRR cho text→image và image→text, kèm độ trễ encode text trên CPU.

### GĐ 3: Dựng chỉ mục FAISS + đánh giá
- Tập đánh giá cố định: lấy mẫu 5,000 sản phẩm, seed 42 (cùng cách làm lần 1 để so sánh được).
- Thêm đánh giá theo ngành hàng (27 nhóm cấp 2).
- Tiêu chí xong: báo cáo `reports/benchmark_report.md` có phương pháp, số liệu, hạn chế.

### GĐ 4: KG mức A + GraphRAG
- Lấy tên category cha qua `api.tiki.vn/v2/categories?parent_id=` (file hiện chỉ có tên category lá).
- Bộ ba: sản phẩm→category (cây phân cấp), →brand, →seller, →xuất xứ.
- Dùng cho: mở rộng/lọc kết quả FAISS, và đưa facts có cấu trúc vào prompt LLM.
- Đánh giá: so sánh có/không KG trên cùng tập truy vấn (Recall hoặc đánh giá thủ công 50 truy vấn).

### GĐ 5: KG mức B (FashionMMKG tiếng Việt)
- Tách cụm danh từ tiếng Việt (underthesea hoặc VnCoreNLP), dựng quan hệ `is-a`.
- Chọn ảnh đại diện mỗi khái niệm bằng MMR (λ=0.8 như bài báo).
- Tiêu chí xong: thống kê KG giống Bảng 8 của bài báo (số khái niệm, độ sâu, số ảnh/khái niệm).

### GĐ 6: Fine-tune với loss CVA (có điều kiện)
- Chỉ làm nếu GĐ 5 cho KG đủ sạch. Fine-tune encoder đa ngôn ngữ với ITC + CVA trên Kaggle T4.
- So sánh trước/sau fine-tune trên cùng tập đánh giá. Nếu không cải thiện thì ghi nhận kết quả âm, không ép.

### GĐ 7: Sản phẩm demo
- Giao diện: ô gõ tiếng Việt + tải ảnh, lưới sản phẩm (ảnh, tên, giá, link Tiki), khung tư vấn.
- Triển khai ở nơi HR mở link là dùng (ví dụ Hugging Face Spaces). Cần kiểm tra giới hạn dung lượng và CPU của nền tảng trước khi chọn.
- README ngắn: demo làm gì, số liệu, cách chạy lại.

## 4. Rủi ro đã biết

| Rủi ro | Giảm thiểu |
|---|---|
| Model đa ngôn ngữ không đủ tốt cho tiếng Việt | GĐ 2 đo trước khi đầu tư các bước sau |
| Tải 60k ảnh bị chặn/ratelimit | giới hạn tốc độ, resume, ghi log lỗi |
| KG mức B nhiễu (tên Tiki nhồi từ khoá) | thống kê chất lượng, lọc theo tần suất |
| Fine-tune không cải thiện | chấp nhận kết quả âm, dừng ở GĐ 5 |
| Dùng API LLM cho demo công khai tốn chi phí/hạn mức | cân nhắc model local hoặc giới hạn số lượt |
| Dữ liệu cào từ Tiki: cân nhắc điều khoản sử dụng khi công khai demo | chỉ hiển thị link về Tiki, không lưu hộ ảnh gốc ở chỗ công khai nếu có thể |

## 5. Checklist

- [x] GĐ 0: kiểm tra và sửa benchmark lần 1
- [ ] GĐ 1: làm sạch + tải ảnh
- [x] GĐ 2: sàng lọc encoder (xem `reports/phase2_report.md`). Chọn **LAION CLIP XLM-R** làm model chính (text→ảnh R@1 50.55% so với CLIP gốc 10.00%, N=2000). Jina-CLIP-v2 và SigLIP 2 chưa đo, tuỳ chọn trên Kaggle.
- [x] GĐ 3: FAISS + benchmark (xem `reports/phase3_report.md`). Chạy hoàn toàn trên CPU, 38.5 phút. Dùng **Flat** (2.58 ms, chính xác 100%) cho demo; LAION T2I R@1 38.74% (5,000 ứng viên), 15.82% (toàn danh mục)
- [x] GĐ 4: KG mức A + gợi ý theo mẫu cố định (xem `reports/phase4_report.md`). LLM local để sau theo yêu cầu. Đã sửa lỗi KG đẩy mất sản phẩm gần nhất (`protect=3`)
- [ ] GĐ 5: KG mức B
- [ ] GĐ 6: fine-tune CVA (có điều kiện)
- [ ] GĐ 7: demo công khai
