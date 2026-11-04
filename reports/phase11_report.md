# GĐ 11: Chế độ «Tư vấn» (bước G của KG-RAG bằng LLM cục bộ)

Ngày: 2026-11-05. Mã: `scripts/advisor.py` (mới), tab «💬 Tư vấn» trong `app/app.py`. Cache câu mẫu: `data/cache/advisor_cache.json`.

## 1. Luồng
1. **Planner (LLM):** câu ý định → JSON 1–5 món (`truy_van` ngắn giống tên sản phẩm) + 2 câu hỏi gợi ý tiếp. JSON schema chặt (`response_format`).
2. **Ngân sách (luật, không LLM):** «khoảng 500k», «dưới 2 triệu», «1tr5» → giá tối đa mỗi món («khoảng/tầm» nới thêm 20%).
3. **Truy xuất:** mỗi món chạy pipeline tìm kiếm hiện có (dense + BM25 + KG + A2/A3), lọc ngân sách, ưu tiên khác danh mục lá với các món đã chọn nếu top-5 có lựa chọn.
4. **Kiểm tra «kho có món đúng không» (luật):** danh từ chính của truy vấn (âm tiết đầu; hai âm tiết nếu âm tiết đầu là «đồ/bộ/set/máy…») phải có trong tên sản phẩm hoặc tên danh mục; nếu không → gắn nhãn «kho chưa có món đúng · đây là món gần nhất».
5. **Writer (LLM, stream):** lời khuyên 80–120 từ, CHỈ từ danh sách sản phẩm đã truy xuất (tên, giá, danh mục, đánh giá, lượt bán, nhãn «chưa có»).

## 2. Chọn model (LM Studio, CPU Ryzen 7 8845H + iGPU Vulkan, đã tắt suy nghĩ)
| Model | Planner/câu | Writer | Tiếng Việt |
|---|---|---|---|
| Nemotron 3 Nano 4B | ~1 s | ~23 tok/s | không dùng được (đi chỗ lạnh → «trà đá, kem») |
| Qwen3.5 9B | 17–26 s | 6.8 tok/s | tốt |
| Gemma 4 12B QAT | 24–35 s | 5.4 tok/s | tốt nhất |
| Gemma 4 E4B | sập khi nạp/chạy (llama.cpp exit 0xC0000409) | | |
| **Gemma 4 E2B (chọn)** | **~7–9 s** | **~22 tok/s** | khá |

Phát hiện: dù gửi `reasoning_effort: "none"`, E2B vẫn tự «suy nghĩ» và hết token với một số câu (JSON hợp lệ 6/12). Thêm vào system prompt «Trả lời ngay bằng JSON, không suy nghĩ, không giải thích.» → **12/12**, trung vị 7.0 s.

## 3. Kết quả trên 6 câu mẫu (sau khi sửa luật, lần chạy cuối)
| Câu | Các món | Gắn nhãn «chưa có» | Tổng |
|---|---|---|---|
| đi chỗ lạnh 3–5°C | áo khoác lông vũ, áo len cổ lọ, găng tay, mũ len | 0/4 | 13.9 s |
| quà sinh nhật bé gái 5 tuổi | đồ chơi lắp ráp, búp bê, truyện tranh, đồ thủ công (→ quần học sinh) | 1/4 (đúng) | 16.4 s |
| phòng trọ cần mua gì cho bếp | nồi cơm điện, (nồi chiên →) khay nướng, bộ dao, bình dầu ăn | 0/4 | 14.0 s |
| cắm trại 2 ngày 1 đêm | lều, túi ngủ, bếp gas mini, đèn pin | 0/4 | 14.1 s |
| quà 20/10 cho mẹ ~500k (lọc ≤ 600k) | váy maxi, (set mỹ phẩm →) son dưỡng, bộ trà, (khung ảnh →) kệ gỗ | 2/4 (đúng) | 14.8 s |
| sách dạy nấu ăn cho người mới | (sách →) bộ dụng cụ bếp | 1/1 (đúng) | 8.4 s |

Thời gian: planner 4.3–8.9 s, truy xuất 0.05–0.16 s, writer 4.1–7.4 s; tổng 8.4–16.4 s.
Trong app: câu mẫu đã lưu hiện sau 1.2 s; câu mới («đi biển Nha Trang 3 ngày») 13.0 s; hai câu mới gửi cùng lúc → câu thứ hai nhận «máy đang bận» sau 0.1 s; tab tìm kiếm vẫn trả lời 0.11 s trong lúc tư vấn chạy.

Ba lỗi luật tìm ra khi đọc kết quả lần đầu và đã sửa: planner gộp «váy maxi/áo thun» (→ áo thun nam làm quà cho mẹ; nay chỉ lấy vế đầu); luật «khác danh mục» quá gắt («bếp từ» → cân điện tử; nay chỉ đổi nếu top-5 có lựa chọn); kiểm tra «có món đúng» quá lỏng (không gắn nhãn ca nào; nay so danh từ chính).

## 4. Bảo vệ máy khi cả lớp dùng thử
- Mỗi lúc chỉ một câu tư vấn (khoá không chờ); người tới sau được báo bận ngay.
- `SHARE=1` → mặc định chỉ chạy câu mẫu đã lưu (`ADVISOR_FREE=1` để mở câu tự do).
- LM Studio chưa nạp model → `advisor` thử `lms load` một lần; vẫn lỗi → thông báo rõ thay vì treo.

## 5. Hạn chế
- Chất lượng planner của model 2B: đôi lúc hiểu sai ý (trước khi thêm ví dụ mẫu, «đi chỗ lạnh» có lần ra thực phẩm đông lạnh); mới đánh giá trên 6 câu mẫu + vài câu thử, chưa có tập đánh giá lớn và chấm độc lập.
- Chưa có kiểm tra tự động việc writer bịa (giá, tính năng); quan sát tay thấy writer thường chỉ nêu tên sản phẩm, ít nêu số.
- Kho lệch danh mục nên có món chỉ tìm được đồ gần đúng (váy maxi «2 dây lưng trần» làm quà cho mẹ); hệ thống chỉ gắn nhãn được khi danh từ chính khác hẳn.
- Kiểm tra «danh từ chính» là luật đơn giản: có thể khắt khe («set mỹ phẩm» → son dưỡng bị gắn nhãn) hoặc lỏng («nồi chiên» → khay nướng cho nồi chiên không bị gắn nhãn).
- Cần LM Studio chạy song song (+~4 GB RAM cho E2B).
