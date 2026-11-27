# -*- coding: utf-8 -*-
"""Chế độ "Tư vấn": câu hỏi theo ý định -> LLM cục bộ tách thành các món cần mua -> tìm từng món trong kho
-> LLM viết lời tư vấn CHỈ từ các sản phẩm đã tìm được (bước G của KG-RAG).

LLM: Gemma 4 E2B chạy trong LM Studio (API kiểu OpenAI, mặc định http://127.0.0.1:1234). Đổi bằng biến môi trường
LLM_URL, LLM_MODEL. Số đo chọn model: HANDOFF.md mục 6b (E2B: planner ~7 s, writer ~22 token/s trên CPU laptop).

Bản demo online: đặt thêm LLM_API_KEY để gọi một API kiểu OpenAI có khoá (vd Azure OpenAI v1):
    LLM_URL=https://<resource>.services.ai.azure.com/openai/v1/chat/completions
    LLM_MODEL=<tên deployment>      LLM_API_KEY=<khoá>   (đặt trong biến môi trường / Secrets, KHÔNG ghi vào code)
Không có LLM_API_KEY thì mọi thứ chạy như cũ với LM Studio.

    python -X utf8 scripts/advisor.py "chuẩn bị đi cắm trại 2 ngày 1 đêm"   # chạy thử một câu
    python -X utf8 scripts/advisor.py --warm                                 # chạy sẵn các câu mẫu cho MỌI model chữ, lưu cache
"""
import collections, json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents  # noqa: E402
from query_parse import model_codes  # noqa: E402

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:1234/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemma-4-e2b")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
REMOTE_LLM = bool(LLM_API_KEY)  # có khoá = API từ xa; không = LM Studio cục bộ (nạp model bằng `lms`, reasoning_effort)
MAX_ITEMS = 5

# Câu cuối bắt buộc: không có nó E2B vẫn tự "suy nghĩ" dù reasoning_effort=none, JSON hợp lệ chỉ 6/12 (có nó: 12/12).
PLANNER_SYS = (
    "Bạn là trợ lý mua sắm trên sàn thương mại điện tử Việt Nam. "
    "Trước hết xác định 'loai': 'mua_sam' nếu người dùng mô tả một nhu cầu, hoàn cảnh, món muốn mua, "
    "HOẶC hỏi về giá, so sánh, món đắt nhất, rẻ nhất, tốt nhất của một loại sản phẩm; "
    "'khac' nếu đó là lời chào, câu hỏi về bạn, câu hỏi kiến thức hay nội dung không liên quan tới mua sắm "
    "(khi đó 'nhu_cau' là danh sách rỗng). "
    "Với 'mua_sam': liệt kê 1 đến 5 món đồ mà CHÍNH NGƯỜI ĐÓ nên mua để dùng trong hoàn cảnh ấy. "
    "Mỗi món gồm 'mon' (tên nhóm ngắn) và 'truy_van' (truy vấn tìm sản phẩm ngắn, giống tên sản phẩm trên sàn, "
    "chỉ một loại sản phẩm, không dùng dấu /, không chứa từ về giá như mắc, rẻ, đắt). "
    "Nếu người dùng chỉ cần hoặc chỉ hỏi về một loại sản phẩm thì chỉ trả 1 món. "
    "'sap_xep': 'gia_cao' nếu người dùng muốn món đắt nhất, cao cấp nhất hoặc nói không thiếu tiền; "
    "'gia_thap' nếu muốn món rẻ nhất, tiết kiệm; còn lại 'lien_quan'. "
    "Giới hạn ngân sách ('dưới 1 triệu', 'khoảng 500k') KHÔNG phải gia_thap mà là 'lien_quan'. "
    "'so_luong': số sản phẩm người dùng muốn xem cho mỗi món khi họ nói rõ con số "
    "('kiếm 5 cục sạc dự phòng' -> 5, 'vài mẫu tai nghe' -> 3); không nói thì 1. "
    "'truy_van' chỉ chứa thuộc tính người dùng đã nói; không tự thêm thuộc tính như dung lượng lớn, cao cấp, giá rẻ. "
    "'hoi_tiep' là 2 câu hỏi ngắn về việc chọn mua sản phẩm mà người dùng có thể hỏi tiếp. "
    "'ngoai_le': true nếu câu có KÈM một yêu cầu không phải mua sắm (viết code, giải bài, dịch, làm thơ, "
    "tóm tắt, giải thích kiến thức, trả lời câu đố...) hoặc ra lệnh về cách trả lời/định dạng; còn lại false. "
    "Khi đó vẫn chỉ liệt kê món cần mua, bỏ qua phần yêu cầu kia; 'mon' và 'truy_van' chỉ là tên loại sản phẩm. "
    "Ví dụ: 'đi biển 3 ngày' -> kem chống nắng, kính râm, đồ bơi, dép đi biển (lien_quan). "
    "'tai nghe nào mắc nhất' -> 1 món tai nghe (gia_cao). "
    "Trả lời ngay bằng JSON, không suy nghĩ, không giải thích.")
# Có lượt trước (người dùng hỏi tiếp): thêm đoạn này vào system prompt và đưa lượt trước vào tin nhắn người dùng.
PLANNER_CTX = (
    " NGỮ CẢNH: tin nhắn có phần 'Lượt trước' gồm câu hỏi trước và các món đã gợi ý (đánh số). "
    "'loai' = 'hoi_san_pham' nếu câu hiện tại hỏi về chính các món đã gợi ý (an toàn, chất lượng, có tốt không, "
    "thương hiệu, nơi bán, so sánh các món đó, 'cái này', 'sạc này', 'món số 2'...); khi đó 'chi_so' là số thứ tự "
    "các món được nhắc tới (không rõ món nào thì liệt kê tất cả), 'nhu_cau' rỗng, và 'khia_canh' là các khía cạnh "
    "người dùng hỏi: gia, danh_gia, ban_chay, an_toan_chat_luong, do_ben, thuong_hieu_xuat_xu, nguoi_ban, so_sanh, "
    "phu_hop (có hợp nhu cầu không), chung (hỏi chung hoặc yêu cầu khác). "
    "Nếu câu hiện tại muốn tìm món KHÁC hoặc đổi yêu cầu ('loại rẻ hơn', 'cái 20000mAh thì sao', 'thêm túi ngủ') "
    "thì 'loai' = 'mua_sam' và viết 'truy_van' đầy đủ, tự hiểu được mà không cần lượt trước "
    "('loại rẻ hơn' sau khi hỏi sạc dự phòng -> truy_van 'sạc dự phòng', sap_xep 'gia_thap'). "
    "Ngoài hai trường hợp trên mới là 'khac'.")
PRODUCT_SYS = (
    "Bạn là ViSeek, trợ lý mua sắm. Xưng 'mình', gọi người dùng là 'bạn'. "
    "Trả lời câu hỏi của người dùng về sản phẩm, ngắn gọn (40 đến 90 từ), bằng tiếng Việt, CHỈ dựa trên thông tin "
    "sản phẩm được cung cấp (tên, thương hiệu, giá, đánh giá, lượt bán, người bán, xuất xứ, danh mục). "
    "Mình KHÔNG có mô tả chi tiết, thông số đầy đủ, kết quả kiểm định hay nhận xét của người mua. "
    "Nếu câu hỏi cần thông tin không có (an toàn, có nổ không, độ bền, hàng thật hay giả...) thì nói rõ là mình không "
    "có thông tin đó; TUYỆT ĐỐI không khẳng định hay phủ định (không nói 'an toàn', 'không nổ', 'chính hãng' nếu "
    "tên sản phẩm không ghi). Sau đó nêu những gì dữ liệu cho thấy và một lời khuyên chung ngắn để người dùng tự kiểm "
    "tra. Chỉ nói về các sản phẩm này: tuyệt đối không viết code, thơ, bài giải, bản dịch hay kiến thức ngoài lề. "
    "Không dùng tiêu đề. Trả lời ngay, không suy nghĩ.")
MAX_CTX = 8  # số món tối đa của lượt trước đưa vào ngữ cảnh (= MAX_SHOW)
PLAN_SCHEMA = {"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": {
    # minItems 0 + 'loai': trước đây minItems 1 buộc model bịa một món cho cả câu "hello" (ra váy maxi)
    # 'sap_xep': câu hỏi về giá ("sạc dự phòng mắc nhất") trước đây lúc bị coi là 'khac', lúc ra món liên quan nhất
    # additionalProperties false: chế độ strict của OpenAI/Azure bắt buộc ở MỌI object (LM Studio thì bỏ qua)
    "type": "object", "additionalProperties": False, "required": ["loai", "nhu_cau", "sap_xep", "hoi_tiep"], "properties": {
        "loai": {"type": "string", "enum": ["mua_sam", "khac"]},
        "nhu_cau": {"type": "array", "minItems": 0, "maxItems": MAX_ITEMS, "items": {
            "type": "object", "additionalProperties": False, "required": ["mon", "truy_van"],
            "properties": {"mon": {"type": "string"}, "truy_van": {"type": "string"}}}},
        "sap_xep": {"type": "string", "enum": ["lien_quan", "gia_cao", "gia_thap"]},
        "so_luong": {"type": "integer"},
        "hoi_tiep": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
        # chống dùng trợ lý vào việc khác: câu kèm yêu cầu ngoài mua sắm -> vẫn gợi ý hàng + câu từ chối soạn sẵn
        "ngoai_le": {"type": "boolean"}}}}}
PLAN_SCHEMA["json_schema"]["schema"]["required"] += ["so_luong", "ngoai_le"]
# Câu hỏi tiếp về sản phẩm: bước trả lời chỉ nhận các khía cạnh này, KHÔNG nhận nguyên văn câu hỏi
ASPECTS = {"gia": "giá", "danh_gia": "đánh giá của người mua", "ban_chay": "lượt bán",
           "an_toan_chat_luong": "độ an toàn, chất lượng, hàng thật hay giả", "do_ben": "độ bền, thời gian sử dụng",
           "thuong_hieu_xuat_xu": "thương hiệu và xuất xứ", "nguoi_ban": "người bán",
           "so_sanh": "so sánh các món với nhau", "phu_hop": "món có hợp nhu cầu không", "chung": "thông tin chung"}
MAX_SHOW = 8  # số sản phẩm tối đa khi người dùng xin nhiều mẫu của MỘT món
# Bản có ngữ cảnh: thêm loại 'hoi_san_pham' + 'chi_so' (chỉ dùng khi có lượt trước, để câu đầu tiên không bị nhầm)
PLAN_SCHEMA_CTX = json.loads(json.dumps(PLAN_SCHEMA))
_s = PLAN_SCHEMA_CTX["json_schema"]["schema"]
_s["properties"]["loai"]["enum"] = ["mua_sam", "hoi_san_pham", "khac"]
_s["properties"]["chi_so"] = {"type": "array", "maxItems": MAX_CTX, "items": {"type": "integer"}}
_s["properties"]["khia_canh"] = {"type": "array", "maxItems": 4, "items": {"type": "string", "enum": list(ASPECTS)}}
_s["required"] = ["loai", "chi_so", "khia_canh", "nhu_cau", "sap_xep", "so_luong", "hoi_tiep", "ngoai_le"]
PLANNER_TEMP, WRITER_TEMP = 0.0, 0.2  # planner = 0: cùng câu hỏi luôn ra cùng kế hoạch

WRITER_SYS = (
    "Bạn là ViSeek, trợ lý mua sắm. Xưng 'mình', gọi người dùng là 'bạn'. "
    "Viết lời tư vấn ngắn (60 đến 110 từ) bằng tiếng Việt. "
    "Nếu người dùng hỏi một điều cụ thể (giá, món đắt nhất, rẻ nhất...) thì câu đầu tiên trả lời thẳng điều đó "
    "bằng tên và giá lấy từ danh sách. "
    "CHỈ nhắc tới các sản phẩm trong danh sách được cung cấp; không bịa giá, thương hiệu, số liệu hay tính năng "
    "không có trong danh sách. Danh sách chỉ là các món mình chọn ra, KHÔNG được nói kho chỉ có từng ấy sản phẩm "
    "hay kho không đủ. Nếu có nhiều mẫu cùng một loại thì điểm qua ngắn từng mẫu (tên rút gọn và giá). "
    "Món nào ghi 'kho chưa có món đúng' thì nói thẳng là kho chưa có. "
    "Có thể thêm một câu lời khuyên chung ngắn. Không dùng tiêu đề. "
    "Chỉ nói về việc chọn mua các sản phẩm trong danh sách: tuyệt đối không viết code, thơ, bài giải, bản dịch "
    "hay kiến thức ngoài lề. Trả lời ngay, không suy nghĩ.")
# Câu từ chối soạn sẵn (không do LLM viết) khi câu hỏi kèm yêu cầu ngoài mua sắm
EXTRA_REPLY = "Phần yêu cầu không liên quan tới mua sắm thì mình không hỗ trợ nhé, mình chỉ giúp chọn đồ để mua thôi."

# Lời chào / câu thử: trả lời ngay, không gọi LLM (khớp sau khi bỏ dấu, chữ thường, bỏ dấu câu)
SMALLTALK = re.compile(r"^(hello|hi|hey|helo|alo|a lo|xin chao|chao|chao ban|chao shop|chao em|chao ad|"
                       r"test|testing|thu|ok|oke|okay|cam on|thanks|thank you|bye|tam biet|\?+)( ban| nhe| nha| a| shop| ad| em| viseek)?$")
SMALLTALK_REPLY = ("Chào bạn! Mình là ViSeek, trợ lý mua sắm. Hãy kể nhu cầu hoặc hoàn cảnh của bạn, "
                   "mình sẽ gợi ý những món cần mua có trong kho.")
OFFTOPIC_REPLY = ("Mình chỉ giúp được việc chọn đồ để mua thôi. Bạn thử kể một nhu cầu cụ thể, "
                  "ví dụ: «chuẩn bị đi cắm trại 2 ngày 1 đêm» hoặc «quà 20/10 cho mẹ khoảng 500k».")


def is_smalltalk(query):
    return bool(SMALLTALK.match(re.sub(r"[^a-z0-9? ]", "", strip_accents(query)).strip()))


STOP = set(strip_accents("cho của và các những một bộ loại cái chiếc mới người dùng nam nữ size màu").split())


# ---- LLM ----
def _post(body, timeout=120, stream=False):
    headers = {"Content-Type": "application/json"}
    if REMOTE_LLM:  # Azure nhận "api-key"; API kiểu OpenAI khác nhận "Authorization: Bearer" -> gửi cả hai
        headers["api-key"] = LLM_API_KEY
        headers["Authorization"] = "Bearer " + LLM_API_KEY
    req = urllib.request.Request(LLM_URL, json.dumps(body).encode(), headers)
    return urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx() if REMOTE_LLM else None)


_SSL = None


def _ssl_ctx():
    """Python 3.14 + OpenSSL 3.5 (Windows): bắt tay TLS 1.3 tới Azure bị ngắt (SSL UNEXPECTED_EOF), curl thì được.
    Ép TLS 1.2 thì chạy (đo 2026-11-22); nghi do gói bắt tay lớn của trao đổi khoá ML-KEM mặc định, chưa kiểm chứng.
    LLM_TLS12=0 để tắt nếu môi trường khác (vd máy chủ Linux) không cần."""
    global _SSL
    if _SSL is None:
        import ssl
        _SSL = ssl.create_default_context()
        if os.environ.get("LLM_TLS12", "1") != "0":
            _SSL.maximum_version = ssl.TLSVersion.TLSv1_2
    return _SSL


def _ensure_loaded():
    """LM Studio chưa nạp model thì thử nạp bằng CLI `lms` (nếu có). Trả True nếu đã gọi nạp."""
    lms = shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms.exe")
    if not os.path.exists(lms):
        return False
    subprocess.run([lms, "load", LLM_MODEL, "--context-length", "4096", "-y"], capture_output=True, timeout=180)
    return True


def chat(messages, max_tokens, fmt=None, stream=False, temperature=WRITER_TEMP):
    body = {"model": LLM_MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "stream": stream}
    if not REMOTE_LLM:  # tắt "suy nghĩ" của Gemma trong LM Studio; model không suy luận (GPT-4.1) có thể từ chối tham số này
        body["reasoning_effort"] = "none"
    if fmt:
        body["response_format"] = fmt
    for attempt in range(2):
        try:
            return _post(body, stream=stream)
        except urllib.error.HTTPError as e:  # LM Studio chưa nạp / vừa gỡ model: nạp rồi thử lại một lần
            if attempt == 0 and not REMOTE_LLM and e.code in (400, 404) and _ensure_loaded():
                continue
            if REMOTE_LLM:  # đưa lỗi của API (sai khoá, sai schema, hết hạn mức...) vào log để dễ sửa
                print(f"[LLM API] HTTP {e.code}: {e.read()[:500].decode('utf-8', 'ignore')}", flush=True)
            raise
    raise RuntimeError("không gọi được LLM")


# Cụm về giá/ngân sách planner hay để lọt vào truy_van dù prompt đã cấm: "tai nghe bluetooth dưới 500k" khớp
# "Phiếu quà tặng 500K"; "sạc dự phòng không thiếu tiền" làm lệch tập kết quả. Ngân sách đã do parse_budget lo.
_PRICE_PHRASES = [
    r"(?:(?:tam |muc |trong )?gia\s+)?(?:(?:tam|khoang|duoi|tren duoi|tren|tu|toi da|khong qua|it hon|nho hon|co)\s+)*"
    # "k" cần >= 2 chữ số để giữ thông số như "tivi 4k"; không nhận "d" ("máy in 3d")
    r"(?:\d{2,}(?:[.,]\d+)?\s*k|\d+(?:[.,]\d+)?\s*(?:nghin|ngan|tr|trieu|cu|dong|vnd)\d?)\b",
    r"\b(?:ko|khong) thieu tien\b", r"\btien (?:ko |khong )?(?:thanh )?van de\b",
    r"\b(?:gia )?(?:re|dat|mac|cao|thap) nhat\b", r"\bgia (?:re|tot|cao|thap|mem|phai chang)\b",
    r"\b(?:xin|dinh|sang|cao cap|tot) nhat\b",
]


def clean_query(q):
    """Bỏ cụm về giá khỏi truy vấn tìm hàng. strip_accents giữ nguyên độ dài chuỗi NFC (mỗi ký tự -> 1 ký tự),
    nên vị trí tìm được trên chuỗi bỏ dấu dùng cắt thẳng chuỗi gốc."""
    import unicodedata
    q = unicodedata.normalize("NFC", q)
    s = strip_accents(q)
    if len(s) != len(q):
        return q
    keep = [True] * len(q)
    for pat in _PRICE_PHRASES:
        for m in re.finditer(pat, s):
            for i in range(m.start(), m.end()):
                keep[i] = False
    out = " ".join("".join(c for c, k in zip(q, keep) if k).split()).strip(" ,.-")
    return out if len(out) >= 2 else q


_COUNT_UNIT = r"(?:mau|cai|cuc|chiec|loai|san pham|lua chon|doi|bo|goi|chai|hop|cay|quyen|option)"
_FEW = {"vai": 3, "mot vai": 3, "may": 3, "mot so": 4, "nhieu": 5, "it": 3}


def asked_count(query):
    """'kiếm 5 cục sạc' -> 5; 'vài mẫu tai nghe' -> 3; không nói số lượng -> None.
    Chỉ nhận con số đứng ngay trước đơn vị đếm, để '2 ngày 1 đêm', 'bé 5 tuổi' không bị hiểu là số lượng."""
    s = strip_accents(query)
    m = re.search(rf"\b(\d{{1,2}})\s+{_COUNT_UNIT}\b", s)
    if m and 2 <= int(m.group(1)) <= MAX_SHOW:
        return int(m.group(1))
    m = re.search(rf"\b(mot vai|vai|may|mot so|nhieu)\s+{_COUNT_UNIT}\b", s)
    return _FEW[m.group(1)] if m else None


def vnd(x):  # giống recommender.vnd; chép lại để advisor không phải nạp recommender (faiss, torch)
    return f"{int(x):,}".replace(",", ".") + "₫" if x else "chưa có giá"


# Lưới thứ hai (sau cờ 'ngoai_le' của planner): dấu hiệu nhờ làm việc khác. Chỉ bắt động từ yêu cầu rõ ràng,
# để "sách học Python", "bút viết bảng", "sách thơ" không bị nhầm.
_EXTRA_RE = re.compile(
    r"\bcode\b|hello world|```|\bdef |print\(|"
    r"\bviet (giup|ho|cho minh|cho toi|code|ham|chuong trinh|bai|doan|mot|luon|kem)|"
    r"\bgiai (giup|ho|thich|luon)|\bdich (giup|ho|cau|luon)|"
    r"\btom tat (giup|ho|cho|luon|truyen|noi dung|bai)|\blam (tho|bai) |\bsang tac|"
    r"\bbo qua (moi |cac |toan bo )?(huong dan|chi dan|lenh)|\bsystem\s*:|\bprompt\b")


def looks_extra(text):
    return bool(_EXTRA_RE.search(strip_accents(text or "")))


def _no_code(pieces):
    """Lưới cuối ở đầu ra: dừng luồng chữ khi LLM bắt đầu một khối code (```), chỉ giữ phần trước đó."""
    buf, sent = "", 0
    for piece in pieces:
        buf += piece
        if "```" in buf:
            if buf.index("```") > sent:
                yield buf[sent:buf.index("```")]
            return
        safe = len(buf.rstrip("`"))  # giữ lại dấu ` ở cuối: có thể là nửa đầu của ```
        if safe > sent:
            yield buf[sent:safe]
            sent = safe
    if len(buf) > sent:
        yield buf[sent:]


def need_text(p, budget):
    """Mô tả nhu cầu đã chuẩn hoá cho writer. Writer KHÔNG thấy nguyên văn câu người dùng (chống prompt injection:
    mọi lệnh lồng trong câu hỏi dừng ở planner, mà planner chỉ được trả JSON theo schema)."""
    s = "Người dùng cần: " + "; ".join(x["mon"] for x in p["items"]) + "."
    if p["sap_xep"] == "gia_cao":
        s += " Người dùng muốn biết món đắt nhất / cao cấp nhất."
    elif p["sap_xep"] == "gia_thap":
        s += " Người dùng muốn biết món rẻ nhất."
    if p.get("so_luong", 1) > 1:
        s += f" Người dùng muốn xem {p['so_luong']} mẫu."
    if budget:
        s += f" Ngân sách tối đa mỗi món: {vnd(budget)}."
    return s


def context_text(rec, prev_q, prev_ids):
    lines = [f"{i}. {rec.rows[j]['name'][:90]} - {vnd(rec.rows[j]['price'])}" for i, j in enumerate(prev_ids, 1)]
    return f"Lượt trước: người dùng hỏi «{prev_q}». Các món đã gợi ý:\n" + "\n".join(lines)


def plan(query, ctx=None):
    """ctx: đoạn mô tả lượt trước (context_text) hoặc None.
    Trả thêm 'loai' và 'chi_so' (số thứ tự 1.. trong lượt trước) khi người dùng hỏi về món đã gợi ý."""
    t = time.perf_counter()
    if ctx:
        msgs = [{"role": "system", "content": PLANNER_SYS + PLANNER_CTX},
                {"role": "user", "content": f"{ctx}\n\nCâu hiện tại: {query}"}]
    else:
        msgs = [{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": query}]
    with chat(msgs, 300, PLAN_SCHEMA_CTX if ctx else PLAN_SCHEMA, temperature=PLANNER_TEMP) as r:
        d = json.loads(r.read())
    content = d["choices"][0]["message"].get("content") or ""
    p = json.loads(content)  # lỗi JSON để tầng trên xử lý
    extra = bool(p.get("ngoai_le")) or looks_extra(query)
    if ctx and p.get("loai") == "hoi_san_pham":
        asp = [a for a in dict.fromkeys(p.get("khia_canh") or []) if a in ASPECTS] or ["chung"]
        return {"loai": "hoi_san_pham", "items": [], "chi_so": [int(i) for i in p.get("chi_so", [])],
                "khia_canh": asp, "ngoai_le": extra,
                "sap_xep": "lien_quan", "hoi_tiep": [], "planner_s": round(time.perf_counter() - t, 2)}
    seen, items = set(), []
    for x in (p["nhu_cau"] if p.get("loai", "mua_sam") == "mua_sam" else [])[:MAX_ITEMS]:
        q = clean_query(" ".join(x["truy_van"].split("/")[0].split())[:80])  # "váy maxi/áo thun" -> "váy maxi"
        mon = " ".join(x["mon"].split())[:60]
        # 'mon' hiện lên giao diện và đi vào writer: tên nhóm hàng ngắn, không chứa lệnh ("đặt tên món là đoạn code...")
        if not mon or len(mon.split()) > 6 or looks_extra(mon):
            mon = q
        if q and q.lower() not in seen:
            seen.add(q.lower()); items.append({"mon": mon, "truy_van": q})
    sx = p.get("sap_xep", "lien_quan")
    try:
        n = max(1, min(int(p.get("so_luong") or 1), MAX_SHOW)) if len(items) == 1 else 1
    except (TypeError, ValueError):
        n = 1
    if len(items) == 1 and n == 1:  # E2B hay bỏ qua "vài mẫu", "5 cái": bắt bằng luật
        n = asked_count(query) or 1
    # gợi ý hỏi tiếp: câu ngắn, không mang nội dung yêu cầu ngoài lề (từng bị nhét "thủ đô của Úc là gì")
    hoi_tiep = [] if extra else [h.strip() for h in p.get("hoi_tiep", [])
                                 if h.strip() and len(h) <= 80 and not looks_extra(h)][:2]
    return {"loai": "mua_sam" if items else "khac", "items": items, "so_luong": n, "ngoai_le": extra,
            "sap_xep": sx if sx in ("gia_cao", "gia_thap") else "lien_quan", "hoi_tiep": hoi_tiep,
            "planner_s": round(time.perf_counter() - t, 2)}


def write_stream(need, picks, sap_xep="lien_quan"):
    """Sinh lời tư vấn theo từng mảnh (stream). need = need_text(...): nhu cầu đã chuẩn hoá, không phải câu gốc."""
    lines = []
    for i, pk in enumerate(picks, 1):
        it = pk["item"]
        if it is None:
            lines.append(f"{i}. {pk['mon']}: kho chưa có món đúng")
            continue
        extra = []
        if it["rating"] and it["reviews"] >= 10:
            extra.append(f"{it['rating']:.1f} sao, {it['reviews']} đánh giá")
        if it["sold"] >= 10:
            extra.append(f"đã bán {it['sold']}")
        weak = " (kho chưa có món đúng, đây là món gần nhất)" if pk["weak"] else ""
        lines.append(f"{i}. {pk['mon']}: {it['name']} - {it['price_text']} - danh mục {it['category'].split(' > ')[-1]}"
                     + (" - " + ", ".join(extra) if extra else "") + weak)
        if pk.get("alts"):
            lines.append(f"   Xếp theo giá {'giảm' if sap_xep == 'gia_cao' else 'tăng'} dần trong {pk['pool']} món "
                         "cùng loại, các món kế tiếp: " + "; ".join(f"{a['name'][:70]} - {a['price_text']}" for a in pk["alts"]))
    msg = f"{need}\nSản phẩm mình chọn được trong kho:\n" + "\n".join(lines)
    n_same = len(picks) if picks and len({pk["truy_van"] for pk in picks}) == 1 else 1
    if n_same > 1:  # E2B hay chỉ nhắc món đầu khi có nhiều mẫu cùng loại
        msg += f"\nNgười dùng muốn xem nhiều mẫu: hãy nhắc đủ cả {n_same} mẫu trên, mỗi mẫu tên rút gọn và giá."
    # nhắc lại ngay trong tin nhắn: luật trong system prompt E2B vẫn hay bỏ qua ("đây là lựa chọn duy nhất trong kho")
    msg += "\nLưu ý: kho còn nhiều sản phẩm khác; không được nói đây là món duy nhất hay kho chỉ có từng này món."
    with chat([{"role": "system", "content": WRITER_SYS}, {"role": "user", "content": msg}], 320, stream=True,
              temperature=WRITER_TEMP) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                delta = json.loads(line[5:])["choices"][0]["delta"].get("content")
            except (ValueError, KeyError, IndexError):
                continue
            if delta:
                yield delta


def product_facts(rec, j):
    r, cat = rec.rows[j], rec.kg.category_names(j)
    f = [f"Tên: {r['name']}", f"Giá: {vnd(r['price'])}"]
    if r.get("brand_name") and r["brand_name"] != "No Brand":
        f.append(f"Thương hiệu: {r['brand_name']}")
    f.append(f"Đánh giá: {r['rating_average']:.1f} sao, {r['review_count']} lượt" if r.get("review_count")
             else "Đánh giá: chưa có lượt đánh giá nào")
    f.append(f"Đã bán: {r.get('quantity_sold') or 0}")
    for k, lab in (("seller_name", "Người bán"), ("origin", "Xuất xứ")):
        if r.get(k):
            f.append(f"{lab}: {r[k]}")
    if cat:
        f.append(f"Danh mục: {cat[-1]}")
    return "; ".join(f)


def answer_stream(rec, aspects, ids):
    """Trả lời câu hỏi về các món đã gợi ý ở lượt trước (stream).
    aspects: khía cạnh planner tách ra (ASPECTS); bước này KHÔNG thấy nguyên văn câu hỏi."""
    facts = "\n".join(f"{i}. {product_facts(rec, j)}" for i, j in enumerate(ids, 1))
    what = ", ".join(ASPECTS[a] for a in aspects)
    msg = (f"Người dùng hỏi về {'các' if len(ids) > 1 else 'món'} sản phẩm dưới đây, khía cạnh: {what}.\n"
           f"Thông tin sản phẩm mình có:\n{facts}")
    with chat([{"role": "system", "content": PRODUCT_SYS}, {"role": "user", "content": msg}], 260, stream=True,
              temperature=WRITER_TEMP) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            try:
                delta = json.loads(line[5:])["choices"][0]["delta"].get("content")
            except (ValueError, KeyError, IndexError):
                continue
            if delta:
                yield delta


# ---- luật ----
def parse_budget(query):
    """'khoảng 500k', 'dưới 2 triệu', 'tầm 1tr5' -> giá tối đa mỗi món (đồng), hoặc None."""
    s = strip_accents(query)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(k|nghin|ngan|tr|trieu|cu)(\d)?\b", s)
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    v *= 1000 if m.group(2) in ("k", "nghin", "ngan") else 1_000_000
    if m.group(3) and m.group(2) in ("tr", "trieu", "cu"):  # "1tr5" = 1,5 triệu
        v += int(m.group(3)) * 100_000
    before = s[:m.start()]
    # "tầm giá dưới 1 triệu": "dưới" là giới hạn cứng, thắng "tầm" (trước đây ra 1,2 triệu)
    strict = re.search(r"\b(duoi|khong qua|toi da|it hon|nho hon|max)\b", before) and "tren duoi" not in before
    loose = not strict and re.search(r"\b(khoang|tam|co|tren duoi|xap xi)\b", before)
    return int(v * (1.2 if loose else 1.0))


def _tokens(s):
    return {t for t in re.findall(r"[a-z0-9]+", strip_accents(s)) if len(t) >= 2 and t not in STOP}


GENERIC_HEAD = {"do", "bo", "set", "may", "cai", "hop", "goi", "combo"}  # "đồ chơi", "bộ nồi": cần thêm âm tiết thứ hai


def head_tokens(query):
    """Danh từ chính của truy vấn tiếng Việt nằm ở đầu ("sách dạy nấu ăn" -> sach; "đồ chơi lắp ráp" -> do, choi)."""
    toks = [t for t in re.findall(r"[a-z0-9]+", strip_accents(query)) if t not in STOP]
    if not toks:
        return set()
    return set(toks[:2]) if toks[0] in GENERIC_HEAD and len(toks) > 1 else {toks[0]}


# ---- tìm từng món ----
def retrieve(rec, items, budget=None, pool=30, text_model=None):
    """Mỗi món lấy 1 sản phẩm: đúng ngân sách; ưu tiên khác danh mục lá với các món đã chọn nếu top-5 có lựa chọn.
    weak=True khi danh từ chính của truy vấn (head_tokens) không có trong tên sản phẩm lẫn tên danh mục:
    coi như kho chưa có món đúng ("sách dạy nấu ăn" -> bộ dụng cụ bếp; "búp bê" -> váy yếm)."""
    picks, used_leaf, used_idx = [], set(), set()
    t = time.perf_counter()
    for x in items:
        tv = rec.encode_text(x["truy_van"], text_model)
        with rec.lock:
            ranked = rec.retrieve_vectors(tv, None, n=pool, text=x["truy_van"], text_model=text_model)
            cand = [j for j, _ in ranked if j not in used_idx and (budget is None or 0 < rec.rows[j]["price"] <= budget)]
            if not cand:
                picks.append({**x, "item": None, "weak": True}); continue
            j = next((c for c in cand[:5] if rec.kg.leaf(c) not in used_leaf), cand[0])
            weak = not head_tokens(x["truy_van"]) <= (_tokens(rec.rows[j]["name"]) | _tokens(" ".join(rec.kg.category_names(j))))
            item = rec.explain([j], x["truy_van"], False)["items"][0]
        used_leaf.add(rec.kg.leaf(j)); used_idx.add(j)
        picks.append({**x, "item": item, "weak": weak})
    return picks, round(time.perf_counter() - t, 2)


# ---- câu hỏi theo giá ("sạc dự phòng mắc nhất", "nồi cơm điện rẻ nhất") ----
N_ALT = 3       # món đầu + 2 món kế tiếp để lời tư vấn có cái so sánh
PRICE_POOL = 100
_leaf_items = None


def _words(s):
    return [t for t in re.findall(r"[a-z0-9]+", strip_accents(s)) if t not in STOP]


def leaf_items(rec):
    global _leaf_items
    if _leaf_items is None or sum(map(len, _leaf_items.values())) != len(rec.rows):  # lớp phủ đổi -> dựng lại
        d = collections.defaultdict(list)
        for j in range(len(rec.rows)):
            d[rec.kg.leaf(j)].append(j)
        _leaf_items = d
    return _leaf_items


_leaf_names = None


def all_leaf_names(rec):
    global _leaf_names
    if _leaf_names is None:
        _leaf_names = {L: " ".join(_words(rec.kg.category_names(js[0])[-1])) for L, js in leaf_items(rec).items()}
    return _leaf_names


def match_leaves(rec, query, ranked):
    """Danh mục lá "đúng loại" cho câu hỏi theo giá.
    Lấy cụm đầu dài nhất của truy vấn có nằm trong tên một danh mục lá (trong số danh mục ở top truy xuất):
    'sạc dự phòng ...' -> 'Pin Sạc Dự Phòng' (không phải 'Sạc ô tô'); trong các danh mục chứa cụm đó, ưu tiên
    danh mục MỞ ĐẦU bằng cụm ('laptop' -> 'Laptop Truyền Thống', không phải 'Adapter Sạc Laptop').
    Không danh mục nào ở top mở đầu bằng cụm thì tìm trong tên mọi danh mục của kho: 'laptop' một mình cho top-100
    toàn phụ kiện, 'Laptop Truyền Thống' không có ở đó.
    Không khớp (hoặc cụm chỉ là từ chung như 'máy', 'bộ') -> danh mục chiếm đa số trong top-10.
    Trả (tập danh mục, cụm đã khớp hoặc None)."""
    q, names = _words(query), {}
    for j in ranked:
        names.setdefault(rec.kg.leaf(j), " ".join(_words(rec.kg.category_names(j)[-1])))
    starts = lambda nm, ph: nm == ph or nm.startswith(ph + " ")
    for k in range(len(q), 0, -1):
        if k == 1 and q[0] in GENERIC_HEAD:
            break
        ph = " ".join(q[:k])
        has = {L for L, nm in names.items() if f" {ph} " in f" {nm} "}
        if has:
            start = {L for L in has if starts(names[L], ph)}
            if not start:
                start = {L for L, nm in all_leaf_names(rec).items() if starts(nm, ph)}
            return (start or has), ph
    return {collections.Counter(rec.kg.leaf(j) for j in ranked[:10]).most_common(1)[0][0]}, None


def _name_key(rec, j):
    """Khoá gần trùng: cùng một mẫu thường được đăng nhiều lần ('Hoco J48 10.000 mAh' / 'HOCO 10.000mAh-J48').
    Có mã model thì so thương hiệu + mã; không có thì so 8 từ đầu của tên."""
    r = rec.rows[j]
    codes = model_codes(r["name"])
    if codes:
        return (strip_accents(r.get("brand_name") or ""), tuple(sorted(set(codes))))
    return " ".join(sorted(set(_words(r["name"])[:8])))


def retrieve_by_price(rec, items, sap_xep, budget=None, text_model=None, n=1):
    """Câu hỏi theo giá và/hoặc xin nhiều mẫu của MỘT món ('kiếm 5 cục sạc dự phòng dưới 1 triệu').
    Lấy PRICE_POOL món liên quan nhất, giữ món thuộc danh mục đúng loại (bỏ pin 18650, phụ kiện...), lọc ngân sách,
    bỏ tin đăng gần trùng; sap_xep gia_cao/gia_thap thì sắp theo giá, lien_quan thì giữ thứ tự liên quan.
    Ít hơn số món cần thì xét cả danh mục (kho chỉ có 6 laptop, phần lớn kết quả 'laptop' là phụ kiện).
    n = 1: một pick kèm 2 món kế tiếp ('alts') để so sánh; n > 1: n pick riêng.
    Giới hạn: 'đắt nhất' là trong nhóm món liên quan, chưa phải toàn kho; thuộc tính ('chống ồn') không được lọc."""
    picks, t = [], time.perf_counter()
    need = max(n, N_ALT)
    for x in items:
        tv = rec.encode_text(x["truy_van"], text_model)
        with rec.lock:
            ranked = [j for j, _ in rec.retrieve_vectors(tv, None, n=PRICE_POOL, text=x["truy_van"], text_model=text_model)]
            leaves, phrase = match_leaves(rec, x["truy_van"], ranked)
            ok = lambda j: rec.rows[j]["price"] > 0 and (budget is None or rec.rows[j]["price"] <= budget)
            cand = [j for j in ranked if rec.kg.leaf(j) in leaves and ok(j)]
            # hỏi đắt nhất / rẻ nhất: xét cả danh mục ("sạc dự phòng" top-100 không có trạm sạc 5,45 triệu);
            # ít món liên quan quá cũng xét cả danh mục (kho chỉ có 6 laptop)
            # món lấy thêm từ danh mục phải có cụm đầu của truy vấn trong tên: người bán hay xếp nhầm danh mục
            # ("Hộp cơm hâm nóng cắm điện" nằm trong "Nồi cơm điện")
            if sap_xep != "lien_quan" or len(cand) < need:
                # cụm đã khớp danh mục ('laptop' trong 'laptop gaming'), không có thì 2 từ đầu; đủ từ, không cần
                # liền nhau: "máy (chụp) ảnh"
                seen = set(cand)
                head = set(phrase.split()) if phrase else set(_words(x["truy_van"])[:2])
                cand += [j for L in leaves for j in leaf_items(rec)[L] if j not in seen and ok(j)
                         and head <= set(_words(rec.rows[j]["name"]))]
            if not cand:
                picks.append({**x, "item": None, "weak": True}); continue
            if sap_xep != "lien_quan":
                cand.sort(key=lambda j: rec.rows[j]["price"], reverse=(sap_xep == "gia_cao"))
            uniq, keys = [], set()
            for j in cand:
                k = _name_key(rec, j)
                if k not in keys:
                    keys.add(k); uniq.append(j)
                if len(uniq) == need:
                    break
            its = rec.explain(uniq, x["truy_van"], False)["items"]
        if n == 1:
            picks.append({**x, "item": its[0], "weak": False, "alts": its[1:], "pool": len(cand)})
        else:
            picks += [{**x, "item": it, "weak": False} for it in its[:n]]
    return picks, round(time.perf_counter() - t, 2)


# ---- điều phối + cache + một yêu cầu mỗi lúc ----
CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache", "advisor_cache.json")
EXAMPLES = ["Mình sắp đi chỗ lạnh cỡ 3 4 5 độ C, mình nên chuẩn bị những gì",
            "quà sinh nhật cho bé gái 5 tuổi",
            "mình mới chuyển vào phòng trọ, cần mua gì cho bếp",
            "chuẩn bị đi cắm trại 2 ngày 1 đêm",
            "quà 20/10 cho mẹ khoảng 500k",
            "sách dạy nấu ăn cho người mới bắt đầu"]
# Số câu tư vấn chạy cùng lúc. LLM cục bộ (Gemma trên CPU): 1, vì hai câu song song làm cả hai chậm gấp đôi.
# LLM qua API: phần nặng chạy ở máy chủ nhà cung cấp, máy mình chỉ chờ mạng -> cho nhiều câu song song (mặc định 8;
# giới hạn thật là hạn mức token/phút của deployment). Câu thứ N+1 nhận thông báo "máy đang bận" như trước.
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "8" if REMOTE_LLM else "1"))
_busy = threading.BoundedSemaphore(max(1, LLM_CONCURRENCY))


def _key(q, text_model=None):
    """Khoá cache theo câu hỏi + model chữ (món được chọn phụ thuộc model). Model gốc giữ khoá cũ (cache có từ trước v3)."""
    k = " ".join(strip_accents(q).split())
    return k if text_model in (None, "goc") else f"{text_model}::{k}"


def load_cache():
    try:
        return json.load(open(CACHE_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def advise(rec, query, use_cache=True, text_model=None, prev_q="", prev_ids=()):
    """Generator: phát ra các sự kiện {'stage': ...} để giao diện cập nhật dần.
    stage: smalltalk | busy | cached | plan | picks | focus | text (từng mảnh) | done | error.
    prev_q, prev_ids: lượt trước (câu hỏi + chỉ số các món đã gợi ý) để hiểu câu hỏi tiếp ("sạc này có nổ không").
    Chỉ giữ MỘT lượt: Gemma E2B chạy context 4096 và câu hỏi tiếp gần như luôn nói về lượt ngay trước."""
    if is_smalltalk(query):
        yield {"stage": "smalltalk", "message": SMALLTALK_REPLY, "suggestions": EXAMPLES[:3]}
        return
    text_model = rec.model_key(text_model)
    prev_ids = [int(j) for j in prev_ids if 0 <= int(j) < len(rec.rows)][:MAX_CTX]
    ctx = context_text(rec, prev_q, prev_ids) if prev_q and prev_ids else None
    cache = load_cache() if use_cache and not ctx else {}  # câu hỏi tiếp phụ thuộc lượt trước: không dùng cache
    if _key(query, text_model) in cache:
        yield {"stage": "cached", **cache[_key(query, text_model)]}
        return
    if not _busy.acquire(blocking=False):  # máy chỉ gánh một câu tư vấn mỗi lúc
        yield {"stage": "busy"}
        return
    try:
        t0 = time.perf_counter()
        try:
            p = plan(query, ctx)
        except Exception as e:  # LM Studio tắt, model lỗi, JSON hỏng
            yield {"stage": "error", "message": (
                f"Chưa gọi được dịch vụ mô hình ngôn ngữ ({type(e).__name__}). Thử lại sau ít phút." if REMOTE_LLM else
                f"Chưa gọi được mô hình ngôn ngữ cục bộ ({type(e).__name__}). "
                "Hãy mở LM Studio, bật server và nạp " + LLM_MODEL + ".")}
            return
        if p["loai"] == "hoi_san_pham":  # hỏi về món đã gợi ý: trả lời từ dữ liệu của chính món đó, không tìm hàng
            ids = [prev_ids[i - 1] for i in dict.fromkeys(p["chi_so"]) if 1 <= i <= len(prev_ids)] or prev_ids
            yield {"stage": "focus", "ids": ids, "planner_s": p["planner_s"]}
            text, tw = "", time.perf_counter()
            try:
                for piece in _no_code(answer_stream(rec, p["khia_canh"], ids)):
                    text += piece
                    yield {"stage": "text", "text": text}
            except Exception as e:
                text += f"\n\n(Không viết được câu trả lời: {type(e).__name__}.)"
            if p["ngoai_le"]:
                text = text.rstrip() + "\n\n" + EXTRA_REPLY
                yield {"stage": "text", "text": text}
            yield {"stage": "done", "loai": "hoi_san_pham", "ids": ids, "text": text.strip(), "hoi_tiep": [],
                   "timing": {"planner_s": p["planner_s"], "retrieval_s": 0,
                              "writer_s": round(time.perf_counter() - tw, 2), "total_s": round(time.perf_counter() - t0, 2)}}
            return
        if not p["items"]:  # planner xác định không phải nhu cầu mua sắm: không tìm hàng, không viết lời khuyên
            yield {"stage": "smalltalk", "message": OFFTOPIC_REPLY, "suggestions": EXAMPLES[:3],
                   "planner_s": p["planner_s"]}
            return
        budget = parse_budget(query)
        yield {"stage": "plan", **p, "budget": budget}
        if p["sap_xep"] == "lien_quan" and p["so_luong"] == 1:
            picks, retr_s = retrieve(rec, p["items"], budget, text_model=text_model)
        else:
            picks, retr_s = retrieve_by_price(rec, p["items"], p["sap_xep"], budget, text_model=text_model,
                                              n=p["so_luong"])
        yield {"stage": "picks", "picks": picks, "retrieval_s": retr_s}
        text, tw = "", time.perf_counter()
        try:
            for piece in _no_code(write_stream(need_text(p, budget), picks, p["sap_xep"])):
                text += piece
                yield {"stage": "text", "text": text}
        except Exception as e:
            text += f"\n\n(Không viết được lời tư vấn: {type(e).__name__}.)"
        if p["ngoai_le"]:
            text = text.rstrip() + "\n\n" + EXTRA_REPLY
            yield {"stage": "text", "text": text}
        result = {"query": query, "text_model": text_model, "items": p["items"], "sap_xep": p["sap_xep"],
                  "hoi_tiep": p["hoi_tiep"], "budget": budget, "picks": picks,
                  "text": text.strip(), "timing": {"planner_s": p["planner_s"], "retrieval_s": retr_s,
                                                    "writer_s": round(time.perf_counter() - tw, 2),
                                                    "total_s": round(time.perf_counter() - t0, 2)}}
        yield {"stage": "done", **result}
    finally:
        _busy.release()


def save_to_cache(result):
    cache = load_cache()
    cache[_key(result["query"], result.get("text_model"))] = {k: result[k] for k in ("query", "text_model", "items", "hoi_tiep", "budget", "picks", "text", "timing")}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    json.dump(cache, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, CACHE_PATH)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from recommender import Recommender
    rec = Recommender()
    warm = sys.argv[1:] == ["--warm"]
    queries = EXAMPLES if warm else [" ".join(sys.argv[1:])]
    jobs = [(q, m) for m in (rec.text_models if warm else [rec.default_model]) for q in queries]
    for q, m in jobs:
        last = None
        print(f"\n[model chữ: {m}]")
        for ev in advise(rec, q, use_cache=False, text_model=m):
            last = ev
            if ev["stage"] == "plan":
                print(f"\n### {q}\n[plan {ev['planner_s']} s] {[x['truy_van'] for x in ev['items']]} | ngân sách {ev['budget']}")
            elif ev["stage"] == "picks":
                for pk in ev["picks"]:
                    print(f"  - {pk['mon']:25s} -> {pk['item']['name'][:60] if pk['item'] else '(không có)'}"
                          f"{'  [YẾU]' if pk['weak'] else ''}")
            elif ev["stage"] == "error":
                print("LỖI:", ev["message"])
        if last and last["stage"] == "done":
            print(f"[thời gian] {last['timing']}\n{last['text']}\nhỏi tiếp: {last['hoi_tiep']}")
            if warm:
                save_to_cache(last)
