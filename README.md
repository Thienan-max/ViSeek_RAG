# Đồ Án Refactor Lần 2: Multimodal RAG & Knowledge Graph (Dữ liệu Tiki VN)

## 1. Cấu trúc thư mục
```
đồ án refactor lần 2/
├── data/
│   └── tiki_products_60k.jsonl      # Dữ liệu 60,000 sản phẩm sau khi crawl
├── scripts/
│   └── crawl_tiki.py                # Script cào dữ liệu đa luồng, có cơ chế Resume
└── README.md
```

## 2. Tính năng của Script `crawl_tiki.py`
- **Tự động khám phá danh mục (Auto-discovery)**: Quét 26 danh mục gốc và hơn 230 danh mục con trên Tiki để dữ liệu trải đều toàn sàn (Thiết bị số, Thời trang, Gia dụng, Nhà sách, Ô tô xe máy...).
- **Đa luồng (Multi-threaded)**: 5 luồng tải song song, tốc độ trung bình 15 - 25 sản phẩm/giây.
- **Cơ chế chạy tiếp (Resumable)**: Nếu bị dừng đột ngột (tắt máy, mất mạng, Ctrl+C), khi chạy lại script sẽ đọc file cũ và cào tiếp, không bị trùng lặp dữ liệu.
- **Dữ liệu đầy đủ cho Multimodal & Đồ thị**:
  - `id`: Mã SKU Tiki
  - `name`: Tên sản phẩm tiếng Việt
  - `brand_name`: Thương hiệu
  - `price`, `original_price`, `discount_rate`: Giá & khuyến mãi
  - `rating_average`, `review_count`, `quantity_sold`: Tín hiệu độ uy tín
  - `thumbnail_url`: Link ảnh chất lượng cao trên CDN Tiki
  - `primary_category_name`, `primary_category_path`: Phân cấp danh mục
  - `origin`, `seller_name`: Xuất xứ và gian hàng

## 3. Lệnh chạy cào dữ liệu
Chạy từ thư mục gốc `đồ án refactor lần 2`:
```bash
python scripts/crawl_tiki.py --target 60000 --workers 5
```
