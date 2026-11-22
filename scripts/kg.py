# -*- coding: utf-8 -*-
"""Knowledge Graph mức A cho dữ liệu Tiki: Sản phẩm - Category (cây) - Thương hiệu - Gian hàng - Xuất xứ.

Quan hệ (head, relation, tail):
    product  --thuoc_danh_muc-->  category (lá)
    category --con_cua-->         category (cha)
    product  --thuong_hieu-->     brand        (bỏ "No Brand")
    product  --ban_boi-->         seller
    product  --xuat_xu-->         origin       (bỏ khi trống)

Dùng làm module (from kg import KnowledgeGraph) hoặc chạy trực tiếp để xuất triples + thống kê:
    python scripts/kg.py
"""
import json, os, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Gốc dữ liệu CHỈ ĐỌC (data/processed, data/kg, data/images, data/finetune, vector_store) khi phục vụ.
# Mặc định = thư mục dự án; đặt VISEEK_DATA_ROOT để dùng chung dữ liệu với một bản sao khác của dự án.
# Các script dựng dữ liệu (kg.py main, build_index...) vẫn ghi vào ROOT.
DATA_ROOT = os.path.abspath(os.environ.get("VISEEK_DATA_ROOT") or ROOT)
VIRTUAL_ROOTS = {"1", "2"}  # "1" không tồn tại trên API, "2" là "Root"


class KnowledgeGraph:
    def __init__(self, rows, categories):
        self.rows = rows
        self.cat_name = {i: c["name"] for i, c in categories.items() if c.get("name")}
        self.cat_parent = {i: c.get("parent_id") for i, c in categories.items()}
        self.chain = []            # chain[idx] = [id category từ gốc thật tới lá]
        self.by_leaf = defaultdict(list)
        self.by_top = defaultdict(list)
        self.by_brand = defaultdict(list)
        self.by_seller = defaultdict(list)
        for idx, r in enumerate(rows):
            ids = [i for i in r["primary_category_path"].split("/") if i not in VIRTUAL_ROOTS]
            self.chain.append(ids)
            self.by_leaf[ids[-1]].append(idx)
            self.by_top[ids[0]].append(idx)
            if r["brand_name"] and r["brand_name"] != "No Brand":
                self.by_brand[r["brand_name"].lower()].append(idx)
            if r["seller_name"]:
                self.by_seller[r["seller_name"].lower()].append(idx)

    # ---- truy vấn đồ thị ----
    def leaf(self, idx): return self.chain[idx][-1]
    def top(self, idx): return self.chain[idx][0]

    def category_names(self, idx):
        """Danh sách tên category từ gốc đến lá, bỏ id không có tên."""
        return [self.cat_name[i] for i in self.chain[idx] if i in self.cat_name]

    def category_path_text(self, idx, sep=" > "):
        return sep.join(self.category_names(idx))

    def related(self, idx, exclude=(), limit=5):
        """Sản phẩm liên quan theo KG, xếp theo độ gần trong đồ thị: cùng category lá, rồi cùng thương hiệu."""
        ex, out = set(exclude) | {idx}, []
        r = self.rows[idx]
        pools = [("cùng danh mục", self.by_leaf[self.leaf(idx)])]
        if r["brand_name"] and r["brand_name"] != "No Brand":
            pools.append(("cùng thương hiệu", self.by_brand[r["brand_name"].lower()]))
        for label, pool in pools:
            for j in sorted(pool, key=lambda j: -self.rows[j]["quantity_sold"]):
                if j not in ex:
                    out.append((j, label)); ex.add(j)
                if len(out) >= limit:
                    return out
        return out

    # ---- xuất ----
    def triples(self):
        seen = set()
        for idx, r in enumerate(self.rows):
            pid = f"product:{r['id']}"
            ids = self.chain[idx]
            yield pid, "thuoc_danh_muc", f"category:{ids[-1]}"
            for child, parent in zip(ids[1:], ids[:-1]):
                if (child, parent) not in seen:
                    seen.add((child, parent)); yield f"category:{child}", "con_cua", f"category:{parent}"
            if r["brand_name"] and r["brand_name"] != "No Brand":
                yield pid, "thuong_hieu", f"brand:{r['brand_name']}"
            if r["seller_name"]:
                yield pid, "ban_boi", f"seller:{r['seller_name']}"
            if r.get("origin"):
                yield pid, "xuat_xu", f"origin:{r['origin']}"

    def stats(self):
        ids = {i for ch in self.chain for i in ch}
        return {
            "san_pham": len(self.rows), "category": len(ids),
            "category_co_ten": sum(i in self.cat_name for i in ids),
            "category_nhom_goc": len(self.by_top), "category_la": len(self.by_leaf),
            "thuong_hieu": len(self.by_brand), "gian_hang": len(self.by_seller),
            "do_sau_category": {d: sum(len(ch) == d for ch in self.chain) for d in sorted({len(c) for c in self.chain})},
        }


def load_categories(root=DATA_ROOT):
    return json.load(open(os.path.join(root, "data", "kg", "categories.json"), encoding="utf-8"))


def load(root=DATA_ROOT):
    rows = [json.loads(l) for l in open(os.path.join(root, "data", "processed", "tiki_final.jsonl"), encoding="utf-8") if l.strip()]
    return KnowledgeGraph(rows, load_categories(root))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kg = load()
    out = os.path.join(ROOT, "data", "kg", "triples.tsv")
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for h, rel, t in kg.triples():
            f.write(f"{h}\t{rel}\t{t}\n"); n += 1
    s = kg.stats(); s["so_bo_ba"] = n
    json.dump(s, open(os.path.join(ROOT, "data", "kg", "kg_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    for i in (0, 5000, 40000):
        print(f"\n[{i}] {kg.rows[i]['name'][:70]}\n  danh mục: {kg.category_path_text(i)}")
        for j, why in kg.related(i, limit=3):
            print(f"  - ({why}) {kg.rows[j]['name'][:60]}")
