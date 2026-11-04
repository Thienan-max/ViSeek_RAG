# -*- coding: utf-8 -*-
"""
HỆ THỐNG CRAWL DỮ LIỆU TIKI 60,000 SẢN PHẨM (TIKI MOBILE APP GATEWAY)
Phục vụ Đồ án Deep Learning: Multimodal RAG và Knowledge Graph E-Commerce
Sử dụng Tiki Mobile API Endpoint (api.tiki.vn) với Mobile User-Agent để bypass hoàn toàn WAF JS Challenge.
"""

import sys
import os
import re
import time
import json
import random
import argparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Đảm bảo in tiếng Việt mượt mà trên console Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MOBILE_UAS = [
    "Tiki/4.88.0 (Android 12; Pixel 6)",
    "Tiki/4.88.0 (Android 13; Samsung Galaxy S23)",
    "Tiki/4.88.0 (Android 14; Xiaomi 13)",
    "Tiki/4.88.0 (iPhone; iOS 16.5; Scale/3.00)",
    "Tiki/4.88.0 (iPhone; iOS 17.2; Scale/3.00)"
]

def create_session():
    """Tạo session requests với kết nối bền vững và mobile headers"""
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=15, pool_maxsize=15)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def get_mobile_headers():
    return {
        "User-Agent": random.choice(MOBILE_UAS),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "vi-VN,vi;q=0.9",
        "Connection": "keep-alive"
    }

def discover_categories(session):
    """Khám phá các danh mục chính và danh mục con của Tiki qua Mobile Gateway"""
    print("[INFO] Đang nạp danh sách ngành hàng Tiki...")
    
    root_categories = [
        ("1815", "Thiết Bị Số - Phụ Kiện Số"),
        ("1846", "Laptop - Máy Vi Tính - Linh kiện"),
        ("1882", "Điện Gia Dụng"),
        ("1883", "Nhà Cửa - Đời Sống"),
        ("8322", "Nhà Sách Tiki"),
        ("1520", "Làm Đẹp - Sức Khỏe"),
        ("931", "Thời trang nữ"),
        ("915", "Thời trang nam"),
        ("8594", "Ô Tô - Xe Máy - Xe Đạp"),
        ("4221", "Điện Tử - Điện Lạnh"),
        ("6000", "Balo và Vali"),
        ("2549", "Đồ Chơi - Mẹ & Bé"),
        ("1975", "Thể Thao - Dã Ngoại"),
        ("4384", "Bách Hóa Online"),
        ("27498", "Phụ kiện thời trang"),
        ("8371", "Đồng hồ và Trang sức"),
        ("976", "Túi thời trang nữ"),
        ("27616", "Túi thời trang nam"),
        ("15078", "Chăm sóc nhà cửa"),
        ("1789", "Điện Thoại - Máy Tính Bảng"),
        ("1703", "Giày - Dép nữ"),
        ("1686", "Giày - Dép nam"),
        ("1801", "Máy Ảnh - Máy Quay Phim"),
        ("11312", "Voucher - Dịch vụ"),
        ("44792", "NGON"),
        ("17166", "Cross Border - Hàng Quốc Tế")
    ]
    
    categories = [{"id": cid, "name": name, "level": 1} for cid, name in root_categories]
    print(f"[OK] Đã nạp {len(categories)} danh mục gốc chủ lực.")

    # Khám phá danh mục con
    subcategories = []
    major_cat_ids = ["1815", "1846", "1882", "1883", "8322", "1520", "931", "915", "8594", "4221", "2549", "6000"]
    for cid in major_cat_ids:
        sub_url = f"https://api.tiki.vn/v2/categories?parent_id={cid}"
        try:
            r = session.get(sub_url, headers=get_mobile_headers(), timeout=5)
            if r.status_code == 200:
                subs = r.json().get("data", [])
                for s in subs:
                    subcategories.append({
                        "id": str(s.get("id")),
                        "name": f"Sub: {s.get('name')}",
                        "level": 2
                    })
        except:
            pass
        time.sleep(0.05)

    all_cats = categories + subcategories
    print(f"[OK] Tổng số danh mục sẽ quét: {len(all_cats)} danh mục.")
    return all_cats

def fetch_page_mobile(session, category_id, page, max_retries=3):
    """Lấy dữ liệu sản phẩm qua Mobile API Gateway của Tiki"""
    url = f"https://api.tiki.vn/v2/products?limit=40&category={category_id}&page={page}"
    for attempt in range(max_retries):
        try:
            r = session.get(url, headers=get_mobile_headers(), timeout=8)
            if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
                res = r.json()
                return res.get("data", [])
            elif r.status_code == 429:
                time.sleep(1.0 + attempt * 1.0)
        except Exception:
            time.sleep(0.5)
    return []

def clean_product(item):
    """Trích xuất và chuẩn hóa các trường thông tin cần thiết của sản phẩm"""
    if not item or not item.get("id") or not item.get("name"):
        return None

    sold_data = item.get("quantity_sold")
    sold_count = 0
    if isinstance(sold_data, dict):
        sold_count = sold_data.get("value", 0)
    elif isinstance(sold_data, (int, float)):
        sold_count = int(sold_data)

    return {
        "id": item.get("id"),
        "name": item.get("name", "").strip(),
        "brand_name": item.get("brand_name", "") or "No Brand",
        "price": item.get("price", 0),
        "original_price": item.get("original_price", 0),
        "discount": item.get("discount", 0),
        "discount_rate": item.get("discount_rate", 0),
        "rating_average": item.get("rating_average", 0.0),
        "review_count": item.get("review_count", 0),
        "quantity_sold": sold_count,
        "thumbnail_url": item.get("thumbnail_url", ""),
        "primary_category_name": item.get("primary_category_name", ""),
        "primary_category_path": item.get("primary_category_path", ""),
        "url_path": item.get("url_path", ""),
        "seller_name": item.get("seller_name", ""),
        "origin": item.get("origin", "")
    }

def main():
    parser = argparse.ArgumentParser(description="Tiki Mobile Gateway Product Crawler")
    parser.add_argument("--target", type=int, default=60000, help="Số lượng sản phẩm mục tiêu (mặc định: 60000)")
    parser.add_argument("--output", type=str, default="data/tiki_products_60k.jsonl", help="Đường dẫn file đầu ra")
    parser.add_argument("--max_pages", type=int, default=50, help="Số trang tối đa mỗi category (mặc định: 50)")
    parser.add_argument("--delay", type=float, default=0.15, help="Độ trễ an toàn giữa các trang (giây)")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_path = os.path.join(project_root, args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print("=" * 65)
    print("🚀 BẮT ĐẦU CRAWL DỮ LIỆU TIKI (MOBILE APP GATEWAY)")
    print(f"🎯 Mục tiêu: {args.target:,} sản phẩm duy nhất")
    print(f"📁 File lưu: {output_path}")
    print(f"⏱️ Tốc độ: ~{1.0 / max(0.05, args.delay) * 40:.0f} sản phẩm / giây (delay {args.delay}s)")
    print("=" * 65)

    # 1. Cơ chế Resume: Đọc các ID đã có sẵn trong file
    crawled_ids = set()
    if os.path.exists(output_path):
        print("[INFO] Đang nạp dữ liệu cũ để tiếp tục cào (Resume mode)...")
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        if "id" in record:
                            crawled_ids.add(record["id"])
                    except:
                        pass
        print(f"[OK] Đã có sẵn {len(crawled_ids):,} sản phẩm. Cần cào thêm {max(0, args.target - len(crawled_ids)):,} sản phẩm.")

    if len(crawled_ids) >= args.target:
        print(f"[THÀNH CÔNG] File đã đạt mục tiêu {len(crawled_ids):,} sản phẩm! Không cần cào thêm.")
        return

    session = create_session()
    categories = discover_categories(session)

    start_time = time.time()
    total_saved = len(crawled_ids)
    initial_count = len(crawled_ids)
    
    with open(output_path, "a", encoding="utf-8") as out_file:
        for cat_idx, cat in enumerate(categories, 1):
            if total_saved >= args.target:
                break

            cat_id = cat["id"]
            cat_name = cat["name"]
            cat_new_items = 0

            for page in range(1, args.max_pages + 1):
                if total_saved >= args.target:
                    break

                items = fetch_page_mobile(session, cat_id, page)
                if not items:
                    break

                batch_to_write = []
                for item in items:
                    pid = item.get("id")
                    if pid and pid not in crawled_ids:
                        p_clean = clean_product(item)
                        if p_clean:
                            crawled_ids.add(pid)
                            batch_to_write.append(json.dumps(p_clean, ensure_ascii=False))

                if batch_to_write:
                    out_file.write("\n".join(batch_to_write) + "\n")
                    out_file.flush()
                    total_saved += len(batch_to_write)
                    cat_new_items += len(batch_to_write)

                time.sleep(args.delay)

            elapsed = time.time() - start_time
            pct = (total_saved / args.target) * 100
            speed = (total_saved - initial_count) / max(1, elapsed) if elapsed > 0 else 0
            if cat_new_items > 0:
                print(f"[{cat_idx}/{len(categories)}] \"{cat_name[:32]}\" ➔ +{cat_new_items:,} sp mới | Tổng: {total_saved:,}/{args.target:,} ({pct:.1f}%) | {speed:.1f} sp/s")
            else:
                print(f"[{cat_idx}/{len(categories)}] \"{cat_name[:32]}\" ➔ (0 sp mới)")

    elapsed_total = time.time() - start_time
    print("=" * 65)
    print("🎉 HOÀN THÀNH CRAWL DỮ LIỆU TIKI!")
    print(f"📦 Tổng sản phẩm thu thập: {total_saved:,}")
    print(f"⏱️ Tổng thời gian: {elapsed_total / 60:.1f} phút")
    print(f"💾 File kết quả: {output_path}")
    print("=" * 65)

if __name__ == "__main__":
    main()
