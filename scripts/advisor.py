# -*- coding: utf-8 -*-
"""Chế độ "Tư vấn": câu hỏi theo ý định -> LLM cục bộ tách thành các món cần mua -> tìm từng món trong kho
-> LLM viết lời tư vấn CHỈ từ các sản phẩm đã tìm được (bước G của KG-RAG).

LLM: Gemma 4 E2B chạy trong LM Studio (API kiểu OpenAI, mặc định http://127.0.0.1:1234). Đổi bằng biến môi trường
LLM_URL, LLM_MODEL. Số đo chọn model: HANDOFF.md mục 6b (E2B: planner ~7 s, writer ~22 token/s trên CPU laptop).

    python -X utf8 scripts/advisor.py "chuẩn bị đi cắm trại 2 ngày 1 đêm"   # chạy thử một câu
    python -X utf8 scripts/advisor.py --warm                                 # chạy sẵn các câu mẫu cho MỌI model chữ, lưu cache
"""
import json, os, re, shutil, subprocess, sys, threading, time, urllib.error, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bm25 import strip_accents  # noqa: E402

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:1234/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemma-4-e2b")
MAX_ITEMS = 5

# Câu cuối bắt buộc: không có nó E2B vẫn tự "suy nghĩ" dù reasoning_effort=none, JSON hợp lệ chỉ 6/12 (có nó: 12/12).
PLANNER_SYS = (
    "Bạn là trợ lý mua sắm trên sàn thương mại điện tử Việt Nam. "
    "Trước hết xác định 'loai': 'mua_sam' nếu người dùng mô tả một nhu cầu, hoàn cảnh hoặc món muốn mua; "
    "'khac' nếu đó là lời chào, câu hỏi về bạn, câu hỏi kiến thức hay nội dung không liên quan tới mua sắm "
    "(khi đó 'nhu_cau' là danh sách rỗng). "
    "Với 'mua_sam': liệt kê 1 đến 5 món đồ mà CHÍNH NGƯỜI ĐÓ nên mua để dùng trong hoàn cảnh ấy. "
    "Mỗi món gồm 'mon' (tên nhóm ngắn) và 'truy_van' (truy vấn tìm sản phẩm ngắn, giống tên sản phẩm trên sàn, "
    "chỉ một loại sản phẩm, không dùng dấu /). "
    "Nếu người dùng chỉ cần một loại sản phẩm thì chỉ trả 1 món. "
    "'hoi_tiep' là 2 câu hỏi ngắn người dùng có thể hỏi tiếp. "
    "Ví dụ: 'đi biển 3 ngày' -> kem chống nắng, kính râm, đồ bơi, dép đi biển. "
    "Trả lời ngay bằng JSON, không suy nghĩ, không giải thích.")
PLAN_SCHEMA = {"type": "json_schema", "json_schema": {"name": "plan", "strict": True, "schema": {
    # minItems 0 + 'loai': trước đây minItems 1 buộc model bịa một món cho cả câu "hello" (ra váy maxi)
    "type": "object", "required": ["loai", "nhu_cau", "hoi_tiep"], "properties": {
        "loai": {"type": "string", "enum": ["mua_sam", "khac"]},
        "nhu_cau": {"type": "array", "minItems": 0, "maxItems": MAX_ITEMS, "items": {
            "type": "object", "required": ["mon", "truy_van"],
            "properties": {"mon": {"type": "string"}, "truy_van": {"type": "string"}}}},
        "hoi_tiep": {"type": "array", "maxItems": 2, "items": {"type": "string"}}}}}}

WRITER_SYS = (
    "Bạn là trợ lý mua sắm. Viết lời tư vấn ngắn (80 đến 120 từ) bằng tiếng Việt cho người dùng. "
    "CHỈ nhắc tới các sản phẩm trong danh sách được cung cấp; không bịa giá, thương hiệu, số liệu hay tính năng "
    "không có trong danh sách. Món nào ghi 'kho chưa có món đúng' thì nói thẳng là kho chưa có. "
    "Có thể thêm một câu lời khuyên chung ngắn. Không dùng tiêu đề. Trả lời ngay, không suy nghĩ.")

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
    req = urllib.request.Request(LLM_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def _ensure_loaded():
    """LM Studio chưa nạp model thì thử nạp bằng CLI `lms` (nếu có). Trả True nếu đã gọi nạp."""
    lms = shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms.exe")
    if not os.path.exists(lms):
        return False
    subprocess.run([lms, "load", LLM_MODEL, "--context-length", "4096", "-y"], capture_output=True, timeout=180)
    return True


def chat(messages, max_tokens, fmt=None, stream=False):
    body = {"model": LLM_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": max_tokens,
            "reasoning_effort": "none", "stream": stream}
    if fmt:
        body["response_format"] = fmt
    for attempt in range(2):
        try:
            return _post(body, stream=stream)
        except urllib.error.HTTPError as e:  # model chưa nạp / vừa bị gỡ: nạp rồi thử lại một lần
            if attempt == 0 and e.code in (400, 404) and _ensure_loaded():
                continue
            raise
    raise RuntimeError("không gọi được LLM")


def plan(query):
    t = time.perf_counter()
    with chat([{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": query}], 300, PLAN_SCHEMA) as r:
        d = json.loads(r.read())
    content = d["choices"][0]["message"].get("content") or ""
    p = json.loads(content)  # lỗi JSON để tầng trên xử lý
    seen, items = set(), []
    for x in (p["nhu_cau"] if p.get("loai", "mua_sam") == "mua_sam" else [])[:MAX_ITEMS]:
        q = " ".join(x["truy_van"].split("/")[0].split())[:80]  # "váy maxi/áo thun" -> "váy maxi"
        if q and q.lower() not in seen:
            seen.add(q.lower()); items.append({"mon": x["mon"].strip()[:60], "truy_van": q})
    return {"items": items, "hoi_tiep": [h.strip() for h in p.get("hoi_tiep", []) if h.strip()][:2],
            "planner_s": round(time.perf_counter() - t, 2)}


def write_stream(query, picks):
    """Sinh lời tư vấn theo từng mảnh (stream)."""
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
    msg = f"Nhu cầu của người dùng: {query}\nSản phẩm tìm được trong kho:\n" + "\n".join(lines)
    with chat([{"role": "system", "content": WRITER_SYS}, {"role": "user", "content": msg}], 320, stream=True) as r:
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
    loose = re.search(r"\b(khoang|tam|co|tren duoi|xap xi)\b", s[:m.start()])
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


# ---- điều phối + cache + một yêu cầu mỗi lúc ----
CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache", "advisor_cache.json")
EXAMPLES = ["Mình sắp đi chỗ lạnh cỡ 3 4 5 độ C, mình nên chuẩn bị những gì",
            "quà sinh nhật cho bé gái 5 tuổi",
            "mình mới chuyển vào phòng trọ, cần mua gì cho bếp",
            "chuẩn bị đi cắm trại 2 ngày 1 đêm",
            "quà 20/10 cho mẹ khoảng 500k",
            "sách dạy nấu ăn cho người mới bắt đầu"]
_busy = threading.Lock()


def _key(q, text_model=None):
    """Khoá cache theo câu hỏi + model chữ (món được chọn phụ thuộc model). Model gốc giữ khoá cũ (cache có từ trước v3)."""
    k = " ".join(strip_accents(q).split())
    return k if text_model in (None, "goc") else f"{text_model}::{k}"


def load_cache():
    try:
        return json.load(open(CACHE_PATH, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def advise(rec, query, use_cache=True, text_model=None):
    """Generator: phát ra các sự kiện {'stage': ...} để giao diện cập nhật dần.
    stage: smalltalk | busy | cached | plan | picks | text (từng mảnh) | done | error."""
    if is_smalltalk(query):
        yield {"stage": "smalltalk", "message": SMALLTALK_REPLY, "suggestions": EXAMPLES[:3]}
        return
    text_model = rec.model_key(text_model)
    cache = load_cache() if use_cache else {}
    if _key(query, text_model) in cache:
        yield {"stage": "cached", **cache[_key(query, text_model)]}
        return
    if not _busy.acquire(blocking=False):  # máy chỉ gánh một câu tư vấn mỗi lúc
        yield {"stage": "busy"}
        return
    try:
        t0 = time.perf_counter()
        try:
            p = plan(query)
        except Exception as e:  # LM Studio tắt, model lỗi, JSON hỏng
            yield {"stage": "error", "message": f"Chưa gọi được mô hình ngôn ngữ cục bộ ({type(e).__name__}). "
                                                  "Hãy mở LM Studio, bật server và nạp " + LLM_MODEL + "."}
            return
        if not p["items"]:  # planner xác định không phải nhu cầu mua sắm: không tìm hàng, không viết lời khuyên
            yield {"stage": "smalltalk", "message": OFFTOPIC_REPLY, "suggestions": EXAMPLES[:3],
                   "planner_s": p["planner_s"]}
            return
        budget = parse_budget(query)
        yield {"stage": "plan", **p, "budget": budget}
        picks, retr_s = retrieve(rec, p["items"], budget, text_model=text_model)
        yield {"stage": "picks", "picks": picks, "retrieval_s": retr_s}
        text, tw = "", time.perf_counter()
        try:
            for piece in write_stream(query, picks):
                text += piece
                yield {"stage": "text", "text": text}
        except Exception as e:
            text += f"\n\n(Không viết được lời tư vấn: {type(e).__name__}.)"
        result = {"query": query, "text_model": text_model, "items": p["items"], "hoi_tiep": p["hoi_tiep"], "budget": budget, "picks": picks,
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
