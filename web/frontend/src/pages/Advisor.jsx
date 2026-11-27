import { useEffect, useRef, useState } from "react";
import { Send, Sparkles } from "lucide-react";
import { advise, getAdviseExamples } from "../api";
import { modelLabel } from "../components/ModelPicker";
import ProductCard from "../components/ProductCard";

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// Lời LLM chỉ được hiển thị dạng chữ: giữ **đậm** và xuống dòng, không chèn HTML.
function Rich({ text }) {
  return text.split("\n").map((line, i) => (
    <p key={i} className="min-h-[0.5em]">
      {line.split(/(\*\*[^*]+\*\*)/g).map((s, j) => (s.startsWith("**") ? <b key={j}>{s.slice(2, -2)}</b> : s))}
    </p>
  ));
}

function Thinking({ label }) {
  return (
    <div className="flex items-center gap-2 text-sm text-ink-soft">
      <span className="flex gap-1">{[0, 1, 2].map((i) => <span key={i} className="dot h-1.5 w-1.5 rounded-full bg-teal" style={{ animationDelay: `${i * .2}s` }} />)}</span>
      {label}
    </div>
  );
}

// Ai viết lời khuyên: LLM qua API (bản demo online) hay LLM chạy trên máy (bản thuyết trình)
const llmSource = (h) => (h?.llm_remote ? `mô hình ngôn ngữ ${h.llm} (gọi qua API)` : "mô hình ngôn ngữ chạy cục bộ");

function Answer({ a, onAsk, onOpen, health }) {
  if (a.error) return <p className="rounded-2xl bg-clay-soft px-4 py-3 text-sm text-[#7a4a22]">{a.error}</p>;
  if (a.smalltalk) return ( // lời chào / câu không phải nhu cầu mua sắm: không tìm hàng
    <div className="space-y-3">
      <p className="w-fit max-w-[85%] rounded-3xl rounded-bl-md border border-black/5 bg-white px-5 py-3 text-[15px]">{a.smalltalk}</p>
      <div className="flex flex-wrap gap-2">
        {a.suggestions?.map((s) => (
          <button key={s} onClick={() => onAsk(s)} className="rounded-full border border-black/10 bg-white px-3.5 py-1.5 text-left text-xs text-ink-soft hover:border-teal hover:text-teal">{s}</button>
        ))}
      </div>
    </div>
  );
  return (
    <div className="space-y-5">
      {!a.items && !a.focus && <Thinking label="Đang hiểu nhu cầu của bạn… (khoảng 8–10 giây trên CPU)" />}
      {a.focus && ( // câu hỏi tiếp về món đã gợi ý ở lượt trước
        <div className="space-y-2">
          <p className="text-sm text-ink-soft">Bạn đang hỏi về:</p>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {a.focus.map((p) => <ProductCard key={p.idx} p={p} compact onOpen={onOpen} />)}
          </div>
        </div>
      )}
      {a.focus && !a.text && !a.done && <Thinking label="Đang trả lời…" />}
      {a.items && (
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="text-ink-soft">Mình hiểu bạn cần:</span>
          {a.items.map((x) => <span key={x.truy_van} className="rounded-full bg-mist px-3 py-1 text-xs font-medium text-teal-dark">{cap(x.truy_van)}</span>)}
          {a.budget && <span className="text-xs text-ink-soft">· lọc giá ≤ {a.budget.toLocaleString("vi-VN")}₫</span>}
        </div>
      )}
      {a.items && !a.picks && <Thinking label="Đang tìm từng món trong kho…" />}
      {a.picks && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {a.picks.map((pk, i) => (
            <div key={`${i}-${pk.item?.idx ?? pk.truy_van}`} className="flex flex-col gap-2">
              {/* nhiều mẫu cùng một món: chỉ ghi tên món ở thẻ đầu, các thẻ sau giữ chỗ cho thẳng hàng */}
              <p className="text-xs font-semibold uppercase tracking-wider text-ink-soft">
                {i > 0 && a.picks[i - 1].truy_van === pk.truy_van ? " " : cap(pk.truy_van)}
              </p>
              {pk.weak && <span className="w-fit rounded-full bg-clay-soft px-2 py-0.5 text-[11px] font-medium text-[#7a4a22]">kho chưa có món đúng · món gần nhất</span>}
              {pk.item ? <ProductCard p={pk.item} compact onOpen={onOpen} /> : <p className="text-xs text-ink-soft">Không tìm thấy món phù hợp.</p>}
            </div>
          ))}
        </div>
      )}
      {a.picks && !a.text && !a.done && <Thinking label="Đang viết lời khuyên…" />}
      {a.text && (
        <div className="rounded-2xl border border-teal/15 bg-white px-5 py-4 text-[15px] leading-relaxed">
          <p className="mb-1 flex items-center gap-1.5 text-sm font-semibold text-teal"><Sparkles size={15} />{a.focus ? "Trả lời" : "Lời khuyên"}</p>
          <Rich text={a.text} />
        </div>
      )}
      {a.done && !!a.hoi_tiep?.length && (
        <div className="flex flex-wrap gap-2">
          {a.hoi_tiep.map((h) => (
            <button key={h} onClick={() => onAsk(h)} className="rounded-full border border-black/10 bg-white px-3.5 py-1.5 text-left text-xs text-ink-soft hover:border-teal hover:text-teal">{h}</button>
          ))}
        </div>
      )}
      {a.timing && (
        <p className="text-[11px] text-ink-soft/70">
          Hiểu ý {a.timing.planner_s} s · tìm {a.timing.retrieval_s} s · viết {a.timing.writer_s} s · tổng {a.timing.total_s} s
          {a.cached ? " (câu mẫu đã chạy sẵn)" : ""} · lời khuyên do {llmSource(health)} viết, có thể sai.
        </p>
      )}
    </div>
  );
}

export default function Advisor({ onOpen, initialQuery = "", model = "", models = [], health = null }) {
  const [msgs, setMsgs] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [examples, setExamples] = useState([]);
  const endRef = useRef(null);

  useEffect(() => { getAdviseExamples(model).then(setExamples).catch(() => {}); }, [model]); // "trả lời ngay" tuỳ model
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [msgs]);
  const asked = useRef(false);
  useEffect(() => { // link chia sẻ được: #/tu-van?q=...
    if (initialQuery && !asked.current) { asked.current = true; ask(initialQuery); }
  }, [initialQuery]); // eslint-disable-line react-hooks/exhaustive-deps

  const ask = async (q) => {
    q = q.trim();
    if (q.length < 3 || busy) return;
    setInput(""); setBusy(true);
    const id = Date.now();
    // Ngữ cảnh = lượt gần nhất có món hàng (gợi ý hoặc đang được hỏi). Chỉ một lượt: xem advisor.advise.
    const ctx = [...msgs].reverse().find((m) => m.ctx)?.ctx || null;
    setMsgs((m) => [...m, { id, q, model, a: {} }]);
    const patch = (fn) => setMsgs((m) => m.map((x) => (x.id === id ? { ...x, a: fn(x.a) } : x)));
    const setCtx = (c) => setMsgs((m) => m.map((x) => (x.id === id ? { ...x, ctx: c } : x)));
    const ids = (picks) => (picks || []).filter((p) => p.item).map((p) => p.item.idx);
    try {
      await advise(q, (ev) => {
        if (ev.stage === "smalltalk") patch(() => ({ smalltalk: ev.message, suggestions: ev.suggestions }));
        else if (ev.stage === "busy") patch(() => ({ error: "Máy đang trả lời một câu tư vấn khác (máy chủ là một laptop chạy CPU). Thử lại sau ít giây, hoặc chọn một câu mẫu." }));
        else if (ev.stage === "error") patch(() => ({ error: ev.message }));
        else if (ev.stage === "cached") { patch(() => ({ ...ev, done: true, cached: true })); setCtx({ q, ids: ids(ev.picks) }); }
        else if (ev.stage === "plan") patch((a) => ({ ...a, items: ev.items, hoi_tiep: ev.hoi_tiep, budget: ev.budget }));
        else if (ev.stage === "picks") { patch((a) => ({ ...a, picks: ev.picks })); setCtx({ q, ids: ids(ev.picks) }); }
        else if (ev.stage === "focus") { // giữ câu hỏi gốc của lượt trước, thu hẹp về các món đang được hỏi
          patch((a) => ({ ...a, focus: ev.focus }));
          setCtx({ q: ctx?.q || q, ids: ev.focus.map((p) => p.idx) });
        }
        else if (ev.stage === "text") patch((a) => ({ ...a, text: ev.text }));
        else if (ev.stage === "done") patch((a) => ({ ...a, ...ev, done: true }));
      }, undefined, model, ctx);
    } catch (e) {
      patch(() => ({ error: e.message }));
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="mx-auto flex min-h-[70vh] max-w-5xl flex-col px-4 pt-8 sm:px-6">
      <div className="mb-8 text-center">
        <p className="text-xs font-medium uppercase tracking-[.25em] text-teal">Tư vấn AI · {health?.llm_remote ? "LLM qua API" : "chạy cục bộ"}</p>
        <h1 className="font-display text-4xl leading-[1.25] sm:text-5xl sm:leading-[1.22]">Kể hoàn cảnh, ViSeek gợi ý món cần mua</h1>
        <p className="mx-auto mt-3 max-w-2xl text-sm text-ink-soft">
          Mô hình ngôn ngữ {health?.llm_remote ? `(${health.llm})` : "nhỏ (Gemma)"} tách nhu cầu thành từng món, ViSeek tìm từng món trong kho, rồi viết lời khuyên
          <b className="text-ink"> chỉ dựa trên sản phẩm tìm được</b>. Món nào kho chưa có sẽ được nói thẳng.
        </p>
      </div>

      {!msgs.length && (
        <div className="mx-auto grid w-full max-w-3xl gap-3 sm:grid-cols-2">
          {examples.map((e) => (
            <button key={e.query} onClick={() => ask(e.query)}
              className="rounded-2xl border border-black/5 bg-white px-5 py-4 text-left text-sm transition hover:-translate-y-0.5 hover:border-teal/40 hover:shadow-md">
              <span className="block">{e.query}</span>
              {e.cached && <span className="mt-1 block text-[11px] text-teal">trả lời ngay</span>}
            </button>
          ))}
        </div>
      )}

      <div className="flex-1 space-y-10">
        {msgs.map((m) => (
          <div key={m.id} className="fade-up space-y-4">
            <div className="ml-auto w-fit max-w-[85%] rounded-3xl rounded-br-md bg-teal px-5 py-3 text-white">{m.q}</div>
            <Answer a={m.a} onAsk={ask} onOpen={onOpen} health={health} />
            {m.model && <p className="text-[11px] text-ink-soft/70">Tìm món bằng model {modelLabel(models, m.model)}</p>}
          </div>
        ))}
        <div ref={endRef} />
      </div>

      <form onSubmit={(e) => { e.preventDefault(); ask(input); }}
        className="sticky bottom-4 mx-auto mt-10 flex w-full max-w-3xl items-center gap-2 rounded-full border border-black/10 bg-white p-2 pl-5 shadow-[0_10px_30px_-15px_rgba(29,43,44,.5)]">
        <input value={input} onChange={(e) => setInput(e.target.value)} maxLength={200} disabled={busy}
          placeholder={busy ? "Đang trả lời…" : "Ví dụ: chuẩn bị đi cắm trại 2 ngày 1 đêm"}
          className="min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-ink-soft/60" />
        <button disabled={busy || input.trim().length < 3} aria-label="Gửi"
          className="grid h-10 w-10 place-items-center rounded-full bg-teal text-white hover:bg-teal-dark disabled:opacity-40">
          <Send size={17} />
        </button>
      </form>
    </main>
  );
}
