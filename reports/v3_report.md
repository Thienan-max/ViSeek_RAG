# ViSeek v3: chọn model chữ (Gốc / Fine-tune / Fine-tune + KG)

Ngày 2026-11-06. Fine-tune: `reports/ft_report.md`. Số liệu gốc: `reports/v3_app_models.json`, `reports/v3_conflict_conf.json`.

## 1. Thay đổi
| Thành phần | Thay đổi |
|---|---|
| `scripts/recommender.py` | `TEXT_MODELS` gồm `ft` (gallery_l4, mặc định), `ft_kg` (kg_l4) và `goc` (zero-shot). Nhánh ảnh, index ảnh, BM25 và KG dùng chung; mỗi model có index chữ riêng. Model fine-tune chỉ giữ bản sao của layer 8–11 cùng proj (29M tham số); 8 layer đầu dùng chung. `encode_text(text, text_model)` và `recommend(..., text_model=)`. |
| Cổng mâu thuẫn ảnh-chữ | **Luôn dùng vector chữ của model gốc** (ngưỡng 0.7), bất kể đang chọn model nào. Xem mục 3. |
| Bộ lọc ảnh rác | Luôn dùng model gốc (prompt tiếng Anh, ngưỡng chỉnh trên model gốc). |
| Lớp phủ sản phẩm người dùng | `txt.npy` vẫn ghi bằng model gốc; model fine-tune tự mã hoá lại tên khi nạp. |
| `scripts/advisor.py` | Tìm từng món bằng model đã chọn. Cache tách theo model: khoá `ft::<câu>`; model gốc giữ khoá cũ. `--warm` tạo cache cho mọi model. |
| `web/server.py` | Thêm `GET /api/models` (kèm R@1 trên test). `search`, `advise` và `advise/examples` nhận tham số `model`. |
| Giao diện | Ô chọn model trên header: nhóm nút ở màn hình rộng, danh sách chọn trên điện thoại. Đổi model khi đang xem kết quả thì tự tìm lại cùng truy vấn (giữ cả ảnh). Link chia sẻ có `&m=`; lựa chọn được nhớ trong localStorage. |
| `scripts/ft_build_index.py` | Dựng `vector_store/laion_xlmr_txt_flat_<run>.index`. Kiểm chứng: `encode_text` trong app cho cos = 1.000000 so với vector lúc đánh giá, ở cả 3 model. |

Tài nguyên: server dùng 3.35 GB RAM với cả 3 model. Mã hoá chữ trung bình 37–43 ms/câu; tìm bằng chữ qua API mất 42–64 ms.

## 2. Đánh giá toàn pipeline (hybrid BM25 + RRF + KG + luật mã/thông số, tham số mặc định)
`scripts/eval_app_models.py`. Truy vấn tên sản phẩm lấy từ tập **test** fine-tune (1,000 sản phẩm).

| Bộ đo | Gốc | Fine-tune | Fine-tune + KG |
|---|---|---|---|
| Tên danh mục → P@10 cùng lá (có dấu) | 55.40 | 55.43 | 55.27 |
| Tên danh mục → P@10 cùng lá (không dấu) | 52.27 | 53.50 | 52.63 |
| Mã model hit@1 | 99.67 | 99.67 | 99.67 |
| Thông số P@10 | 45.41 | 46.12 | 45.41 |
| Tên SP test → hit@1 (có dấu) | 87.0 | **89.0** | 88.7 |
| Tên SP test → hit@1 (không dấu) | 85.1 | 84.8 | 85.3 |

**Ở mức toàn hệ thống, fine-tune gần như không đổi kết quả**, dù riêng encoder tăng +15 điểm R@1 (38.78 lên 53.80). BM25, KG consensus và luật mã/thông số đã bù phần lớn chỗ yếu của encoder gốc. Với truy vấn bằng tên sản phẩm, BM25 gần như khớp đúng từng từ. Trên 600 truy vấn tên danh mục, model fine-tune tốt hơn ở 107 câu, kém hơn ở 89 câu và bằng ở 404 câu.

Fine-tune chỉ cho khác biệt rõ khi truy vấn mô tả nhu cầu mà không trùng từ với tên sản phẩm. Ví dụ (top-1):
| Truy vấn | Gốc | Fine-tune |
|---|---|---|
| tai nghe chống ồn | chụp tai bảo hộ lao động | tai nghe Bluetooth chụp tai chống ồn |
| áo khoác ấm cho mùa đông | khăn quàng cổ | áo khoác phao chần bông |
| sạc dự phòng nhỏ gọn | sạc dự phòng 150W all-in-one | sạc dự phòng mini nhỏ gọn |
| kem chống nắng cho da dầu | kem chống nắng bí đao | kem chống nắng kiềm dầu |
| ao so mi nam tay dai hoa tiet (danh mục) | P@10 cùng lá 20 | 70 |

Cũng có ca fine-tune tệ hơn: «chan vay ngan» P@10 từ 90 xuống 40; «túi tote có khoá» từ 40 xuống 10.

## 3. Cổng mâu thuẫn ảnh-chữ: vì sao luôn dùng model gốc
Dò ngưỡng trên **1,000 sản phẩm tập val** (`scripts/tune_conflict_models.py`), tỉ lệ bị từ chối (%):

| Model, conf | Hợp lệ (tên) | Hợp lệ (danh mục) | Chữ chỉ có thuộc tính | Mâu thuẫn (tên) | Mâu thuẫn (danh mục) |
|---|---|---|---|---|---|
| Gốc 0.7 | 1.5 | 4.3 | 5.0 | 63.1 | 56.8 |
| Fine-tune 0.7 | 1.1 | 5.5 | **9.5** | 69.5 | 59.2 |
| Fine-tune 0.8 | 0.3 | 1.3 | 3.4 | **44.8** | **36.3** |

Model fine-tune «tự tin» về ngành hàng hơn, nên ở ngưỡng 0.7 từ chối nhầm chữ chỉ có thuộc tính gần gấp đôi. Nâng lên 0.8 thì bỏ lọt nhiều mâu thuẫn thật: khi thử trên app, ảnh ghế đôn + «nồi cơm điện» không bị chặn và trả về ví da. Vì vậy cổng này dùng vector chữ của model gốc. Cách này tốn thêm khoảng 40 ms khi truy vấn có cả ảnh lẫn chữ, và giữ nguyên hành vi đã kiểm chứng ở GĐ 5.

## 4. Hạn chế đã biết
- Ghép ảnh với chữ chỉ có thuộc tính (ví dụ ảnh giày + «màu đen») cho kết quả lạc (khẩu trang, vali) **ở cả 3 model**. Đây là điểm yếu có từ trước, không phải lỗi mới của v3.
- Ở phần Tư vấn, planner là LLM nên mỗi lần chạy tách món có thể khác nhau. Khác biệt giữa các model ở trang Tư vấn vì vậy không chỉ do encoder.
- Các tham số hybrid (trọng số BM25, λ/μ của KG) vẫn giữ giá trị chỉnh cho model gốc, chưa chỉnh lại cho model fine-tune.
