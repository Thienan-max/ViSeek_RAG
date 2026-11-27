import { Cpu } from "lucide-react";

// Chọn model chữ (v3). Máy tính: nhóm nút; điện thoại: ô chọn gọn. Rê chuột lên nút để xem số đo trên tập test.
const tip = (m) =>
  `${m.desc}` +
  (m.metrics ? `\nTập test ${m.metrics.n_test.toLocaleString("vi-VN")} SP: R@1 chữ→ảnh ${m.metrics.r1}% (gõ không dấu ${m.metrics.r1_noacc}%)` : "");

export default function ModelPicker({ models: all, value, onChange }) {
  const models = (all || []).filter((m) => !m.hidden); // máy chủ ẩn model phụ ở bản online (VISEEK_UI_MODELS)
  if (!models.length) return null;
  return (
    <div className="flex items-center gap-1.5">
      <Cpu size={15} className="hidden shrink-0 text-ink-soft lg:block" aria-hidden="true" />
      <span className="hidden text-xs text-ink-soft lg:inline">Model</span>
      <div role="radiogroup" aria-label="Chọn model chữ" className="hidden rounded-full border border-black/10 bg-white p-0.5 md:flex">
        {models.map((m) => (
          <button key={m.id} role="radio" aria-checked={value === m.id} title={tip(m)} onClick={() => onChange(m.id)}
            className={`whitespace-nowrap rounded-full px-3 py-1.5 text-xs transition ${
              value === m.id ? "bg-teal text-white" : "text-ink-soft hover:bg-mist"}`}>
            {m.label}
            {m.metrics && <span className={`ml-1.5 hidden tabular-nums xl:inline ${value === m.id ? "text-white/75" : "text-ink-soft/60"}`}>R@1 {m.metrics.r1}</span>}
          </button>
        ))}
      </div>
      <select aria-label="Chọn model chữ" value={value} onChange={(e) => onChange(e.target.value)}
        className="rounded-full border border-black/10 bg-white px-2.5 py-1.5 text-xs text-ink md:hidden">
        {models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
      </select>
    </div>
  );
}

export const modelLabel = (models, id) => models?.find((m) => m.id === id)?.label || id;
