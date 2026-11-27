// Gọi backend FastAPI (web/server.py).

async function asJson(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Lỗi ${res.status}`);
  return data;
}

export const getCategories = () => fetch("/api/categories").then(asJson);
export const getHealth = () => fetch("/api/health").then(asJson);
export const getProduct = (idx) => fetch(`/api/product/${idx}`).then(asJson);
export const getModels = () => fetch("/api/models").then(asJson);
export const getAdviseExamples = (model = "") =>
  fetch(`/api/advise/examples?model=${encodeURIComponent(model)}`).then(asJson);

export function search({ text = "", image = null, k = 12, model = "", cat = "" }) {
  const fd = new FormData();
  fd.append("text", text);
  fd.append("k", String(k));
  fd.append("model", model); // model chữ (v3); rỗng = mặc định của máy chủ
  if (cat) fd.append("cat", cat); // ô ngành hàng: máy chủ lấy theo nhóm KG, không tìm theo chữ
  if (image) fd.append("image", image);
  return fetch("/api/search", { method: "POST", body: fd }).then(asJson);
}

// Tư vấn: đọc luồng Server-Sent Events bằng fetch (dừng hẳn khi xong, không tự kết nối lại như EventSource).
// ctx = { q, ids }: lượt trước (câu hỏi + chỉ số các món đã gợi ý) để máy chủ hiểu câu hỏi tiếp.
export async function advise(query, onEvent, signal, model = "", ctx = null) {
  const p = new URLSearchParams({ q: query, model });
  if (ctx?.q && ctx.ids?.length) { p.set("prev_q", ctx.q); p.set("prev_ids", ctx.ids.join(",")); }
  const res = await fetch(`/api/advise?${p}`, { signal });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `Lỗi ${res.status}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      if (chunk.startsWith("data: ")) onEvent(JSON.parse(chunk.slice(6)));
    }
  }
}
