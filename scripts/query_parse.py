# -*- coding: utf-8 -*-
"""Tách mã model và thông số có đơn vị từ truy vấn / tên sản phẩm (luật, không học máy).

Vì sao cần: encoder kiểu CLIP bắt tốt "loại sản phẩm" nhưng gần như không phân biệt 5L với 8L,
và RRF pha loãng tín hiệu khớp chính xác mã model của BM25 (xem reports/phase6_report.md).

    >>> parse_specs("Nồi chiên không dầu 5,5 lít 1800W")
    {'volume_ml': [5500.0], 'power_w': [1800.0]}
    >>> model_codes("chuột logitech m650 không dây")
    ['m650']
"""
import re

from bm25 import strip_accents

# đơn vị (sau khi bỏ dấu, chữ thường) -> (chiều đo, hệ số quy về đơn vị gốc)
UNITS = {
    "ml": ("volume_ml", 1), "l": ("volume_ml", 1000), "lit": ("volume_ml", 1000), "liter": ("volume_ml", 1000),
    "mg": ("mass_g", 0.001), "g": ("mass_g", 1), "gr": ("mass_g", 1), "gram": ("mass_g", 1), "kg": ("mass_g", 1000),
    "mb": ("storage_gb", 1 / 1024), "gb": ("storage_gb", 1), "tb": ("storage_gb", 1024),
    "mah": ("battery_mah", 1),
    "w": ("power_w", 1), "kw": ("power_w", 1000),
    "v": ("voltage_v", 1),
    "hz": ("freq_hz", 1), "khz": ("freq_hz", 1000),
    "mp": ("camera_mp", 1),
    "inch": ("screen_inch", 1), '"': ("screen_inch", 1),
    "mm": ("length_mm", 1), "cm": ("length_mm", 10), "m": ("length_mm", 1000),
}
# đơn vị dài đặt trước để "ml" không bị bắt thành "m", "kg" trước "g"...
_UNIT_ALT = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
# số (cho phép 5.5 / 5,5) + (khoảng trắng tuỳ chọn) + đơn vị; không dính vào chữ/số trước-sau
SPEC_RE = re.compile(r"(?<![a-z0-9.,])(\d+(?:[.,]\d+)?)\s?(" + _UNIT_ALT + r")(?![a-z0-9])")
SPEC_TOKEN_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:" + _UNIT_ALT + r")$")


def parse_specs(text):
    """{chiều đo: [giá trị đã quy đổi]}; một tên có thể có nhiều giá trị cùng chiều (vd RAM 8GB / ROM 128GB)."""
    out = {}
    for num, unit in SPEC_RE.findall(strip_accents(text)):
        dim, f = UNITS[unit]
        out.setdefault(dim, []).append(float(num.replace(",", ".")) * f)
    return out


def specs_match(query_specs, item_specs, rel_tol=0.01, near_tol=0.2):
    """Điểm khớp thông số, lấy chiều đo tệ nhất:
     1   = mọi chiều đo trong truy vấn đều khớp (lệch <= 1%)
     0.5 = gần đúng (lệch <= 20%, vd hỏi 5L, có 5.5L): vẫn hữu ích hơn sản phẩm không ghi gì
     0   = sản phẩm không ghi chiều đo nào trong truy vấn (không biết)
    -1   = có ghi nhưng lệch xa (hỏi 5L, có 8L)"""
    worst = None
    for dim, qvals in query_specs.items():
        vals = item_specs.get(dim)
        if not vals:
            continue
        gap = min(abs(q - v) / max(q, v, 1e-9) for q in qvals for v in vals)
        s = 1 if gap <= rel_tol else 0.5 if gap <= near_tol else -1
        worst = s if worst is None else min(worst, s)
    return 0 if worst is None else worst


def model_codes(text):
    """Token vừa có chữ vừa có số, dài >= 3, không phải thông số có đơn vị: "m650", "s23", "rtx4060"."""
    toks = re.findall(r"[a-z0-9]+", strip_accents(text))
    return [t for t in toks if len(t) >= 3 and re.search(r"[a-z]", t) and re.search(r"\d", t)
            and not SPEC_TOKEN_RE.match(t)]
