# Fine-tune nhánh chữ LAION XLM-R trên dữ liệu Tiki (khoá nhánh ảnh)

Chạy ngày 2026-11-06, CPU Ryzen 7 8845H (16 luồng, fp32), không GPU. Số liệu gốc: `reports/ft/*.json`, `reports/ft/summary.json`.

## 1. Bài toán và thiết lập
- **Mục tiêu:** cải thiện truy xuất chữ → ảnh cho tên sản phẩm tiếng Việt (có dấu và **gõ không dấu**) mà không phải mã hoá lại 57k ảnh.
- **Cách làm (kiểu LiT, Zhai et al. 2022):** khoá toàn bộ nhánh ảnh ViT-B/32 và 8 layer đầu của XLM-R. Chỉ train **4 layer cuối XLM-R và đầu chiếu (proj)**, tổng 29.2M tham số trên 278M của nhánh chữ. Vector ảnh lấy từ index có sẵn và giữ cố định.
- **Tăng tốc trên CPU:** tính trước hidden state đầu vào layer 8 cho mọi tên, lưu cache fp16 (4.9 GB, dựng mất 28 phút). Kết quả khớp với forward đầy đủ: cos ≥ 0.9999996. Mỗi bước train mất khoảng 4.8 s ở batch 128, so với 6.5 s khi không có cache.
- **Augmentation:** mỗi mẫu có 30% khả năng được thay bằng tên đã bỏ dấu.
- **Chia tập theo nhóm gần trùng** (`ft_split.py`): hai sản phẩm thuộc cùng nhóm nếu ảnh có cos ≥ 0.95 hoặc tên trùng nhau sau khi bỏ dấu. Kết quả là 53,812 nhóm, trong đó 5,498 sản phẩm nằm ở nhóm có từ 2 sản phẩm trở lên. Train 50,031 / val 2,000 / test 5,000, không có nhóm nào nằm ở hai tập.
- **Huấn luyện:** AdamW, lr 2e-5 cho các layer và 1e-4 cho proj, warmup 100 bước, lịch cosine, 2 epoch (780 bước), logit scale cố định ở 100 như lúc pretrain. Mỗi cấu hình mất khoảng 64 phút; cấu hình chỉ train proj mất 33 phút.
- **Đánh giá trên test**, tập này không dùng khi train hay khi chọn checkpoint. Khoảng tin cậy 95% tính bằng bootstrap 1,000 lần; so sánh cặp bằng kiểm định McNemar trên đúng/sai ở top-1, cùng 5,000 truy vấn.

### Bốn cấu hình ablation
| Tên | Train | Negative |
|---|---|---|
| `head` | chỉ proj | trong lô, lô ngẫu nhiên |
| `inbatch_l4` | 4 layer + proj | trong lô, lô ngẫu nhiên (InfoNCE đối xứng) |
| `kg_l4` | 4 layer + proj | 50% số lô dựng từ 16 **danh mục lá của KG** × 8 sản phẩm (hard negative cùng loại) |
| `gallery_l4` | 4 layer + proj | chữ → ảnh: softmax trên **toàn bộ 50k ảnh train**; ảnh → chữ: trong lô |

`gallery` chỉ làm được vì nhánh ảnh đã khoá: vector ảnh không đổi nên tính một lần là dùng suốt quá trình train, mỗi bước chỉ tốn thêm một phép nhân ma trận [128 × 50k].

## 2. Kết quả trên test (5,000 sản phẩm)

| Cấu hình | Chữ→ảnh R@1 (có dấu) | R@10 | Bỏ dấu R@1 | R@10 | Ảnh→chữ R@1 | Toàn 57k ảnh R@1 | R@10 | Tên danh mục→ảnh P@10 (dấu / không) | Tên danh mục→tên SP P@10 |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 38.78 [37.6–40.1] | 75.20 | 23.84 [22.8–25.0] | 48.68 | 46.50 | 15.40 | 42.42 | 27.03 / 8.23 | 23.73 / 5.07 |
| `head` | 47.56 [46.2–49.0] | 88.06 | 32.54 [31.3–33.8] | 70.38 | 50.94 | 19.10 | 53.86 | 28.80 / 9.43 | 24.07 / 5.90 |
| `inbatch_l4` | 49.48 [48.2–50.9] | 89.60 | 35.94 [34.8–37.3] | 75.56 | 53.40 | 20.28 | 55.76 | 30.07 / 10.90 | 26.97 / 7.23 |
| `kg_l4` | 49.80 [48.5–51.2] | 88.94 | 36.14 [34.9–37.4] | 74.08 | 53.42 | 20.70 | 56.18 | 27.67 / 9.17 | 24.47 / 7.17 |
| **`gallery_l4`** | **53.80 [52.6–55.2]** | **91.16** | **39.94 [38.7–41.3]** | **77.18** | **55.42** | **24.80** | **61.02** | **30.60** / 10.47 | 26.57 / 7.53 |

Kiểm định McNemar trên R@1 chữ→ảnh có dấu:
| So sánh | Số câu sửa được | Số câu làm hỏng | p |
|---|---|---|---|
| Zero-shot → `gallery_l4` | 987 | 236 | 1.8e-109 |
| `head` → `inbatch_l4` | 233 | 137 | 6.9e-7 |
| `inbatch_l4` → `gallery_l4` | 385 | 169 | 2.2e-20 |
| `inbatch_l4` → `kg_l4` | 304 | 288 | **0.54** (không khác biệt) |

## 3. Nhận xét
1. **Fine-tune có tác dụng rõ.** Với `gallery_l4`, R@1 chữ→ảnh tăng từ 38.78 lên 53.80 (+15.0 điểm). Khi tìm trên toàn bộ 57k ảnh, R@1 tăng từ 15.40 lên 24.80 và R@10 từ 42.42 lên 61.02.
2. **Gõ không dấu được lợi nhiều nhất về tương đối:** R@1 tăng từ 23.84 lên 39.94 (+67%), R@10 từ 48.68 lên 77.18. Đây là nhờ augmentation bỏ dấu. Tuy vậy, bản bỏ dấu vẫn kém bản có dấu khoảng 14 điểm.
3. **Mở thêm layer thì tốt hơn chỉ train proj,** nhưng phần lớn mức tăng đã có ngay từ proj: riêng proj được +8.8 điểm, mở thêm 4 layer chỉ thêm +1.9 điểm.
4. **Cách chọn negative quan trọng hơn mở thêm layer.** Dùng toàn bộ 50k ảnh làm negative cho thêm +4.3 điểm so với negative trong lô 128 mẫu, cùng thời gian train.
5. **Hard negative lấy từ KG theo cách này KHÔNG giúp.** R@1 không khác `inbatch_l4` (p = 0.54), còn P@10 khi truy vấn bằng tên danh mục lại giảm từ 30.07 xuống 27.67. Giả thuyết: lô gồm nhiều sản phẩm cùng danh mục dạy model tách các sản phẩm cùng loại ra xa nhau, đi ngược với truy vấn ở mức danh mục. Thêm nữa, nhãn danh mục Tiki có nhiễu, nên một phần «hard negative» thực chất là cùng loại. Biến thể `gallery` đã tự có hard negative tự nhiên (mọi ảnh gần giống trong 50k) mà không cần KG.
6. **Không thấy dấu hiệu «quên» với truy vấn khác kiểu:** P@10 khi tìm bằng tên danh mục tăng nhẹ ở mọi cấu hình (27.03 lên 30.60 khi tìm ảnh). Tuy nhiên đây là tập nhỏ (300 danh mục) và mức tăng không lớn.

## 4. Hạn chế và lỗi đã gặp
- **Lỗi đánh giá val khi train (đã sửa):** hàm `evaluate` trong `ft_train.py` lấy điểm của đáp án đúng bằng `(z*g).sum`, nhưng điểm của các ứng viên lại lấy từ `z @ g.T`. Hai phép này lệch nhau khoảng 1.8e-7 do làm tròn, khiến khoảng 36% câu val bị tính là «thua chính nó». Hậu quả: R@1 val in ra trong log bị thấp (zero-shot báo 32.75, giá trị thật là 50.35), và **checkpoint được chọn bằng một thước đo có nhiễu**. Số liệu test ở trên **không bị ảnh hưởng**, vì `ft_eval.py` lấy đường chéo của cùng một ma trận. Tính lại val thật cho checkpoint đã chọn: zero-shot 50.35 / 31.65 (có dấu / bỏ dấu), `head` 59.95 / 45.60, `inbatch_l4` 61.20 / 49.05, `kg_l4` 61.95 / 47.90, `gallery_l4` 66.10 / 51.65; thứ tự giống hệt trên test. Checkpoint có thể chưa phải tốt nhất, tức là con số có thể đang hơi thấp hơn thực tế chứ không bị phóng đại.
- Mỗi cấu hình chỉ chạy một seed và 2 epoch. Chưa biết mức tăng còn tiếp tục nếu train lâu hơn hay không, vì đường cong val ghi lúc train đã bị lỗi nói trên.
- Truy vấn test là **tên sản phẩm**, không phải câu người dùng gõ thật. Model đã quen dạng tên sản phẩm qua 50k mẫu train. Phép thử bằng tên danh mục chỉ phần nào bù cho điểm này.
- Vẫn chưa loại trừ được khả năng LAION đã thấy ảnh Tiki khi pretrain. Tuy vậy, phép so sánh giữa các cấu hình vẫn công bằng vì cùng xuất phát điểm.
- **Chưa đưa vào app ViSeek.** Nếu đưa vào, chỉ cần nạp `best.pt` vào nhánh chữ và dựng lại index chữ từ `data/finetune/runs/gallery_l4/txt_orig.npy`. Index ảnh giữ nguyên. Nhưng trọng số hybrid (BM25/RRF), các ngưỡng mâu thuẫn/ảnh lạ và KG consensus đều được chỉnh theo encoder cũ, nên cần đo lại toàn bộ.

## 5. Tái lập
```
python -X utf8 scripts/ft_split.py                 # ~10 s
python -X utf8 scripts/ft_cache.py --start 8       # ~28 phút, 4.9 GB
bash scripts/ft_ablation.sh                        # ~4.3 giờ: train + đánh giá test 4 cấu hình
python -X utf8 scripts/ft_eval.py --run zero_shot  # ~7 phút
python -X utf8 scripts/ft_compare.py               # bảng + McNemar
```
