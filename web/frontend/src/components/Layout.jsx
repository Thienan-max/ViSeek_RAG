import { MessageCircleHeart, Search } from "lucide-react";
import ModelPicker from "./ModelPicker";

export function Logo() {
  return (
    <a href="#/" className="flex items-center gap-2">
      <svg viewBox="0 0 64 64" className="h-8 w-8" aria-hidden="true">
        <circle cx="28" cy="28" r="17" fill="none" stroke="#1f6f73" strokeWidth="7" />
        <path d="M41 41l13 13" stroke="#b8743f" strokeWidth="8" strokeLinecap="round" />
      </svg>
      <span className="font-display text-2xl font-semibold tracking-tight">Vi<span className="text-teal">Seek</span></span>
    </a>
  );
}

export function Header({ route, models, model, onModel }) {
  const link = (href, label, Icon, active) => (
    <a href={href} title={label} className={`flex items-center gap-1.5 rounded-full px-3 py-2 text-sm transition sm:px-3.5 ${
      active ? "bg-ink text-white" : "text-ink-soft hover:bg-sand"}`}>
      <Icon size={16} /><span className="hidden sm:inline">{label}</span>
    </a>
  );
  return (
    <header className="sticky top-0 z-40 border-b border-black/5 bg-cream/85 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-2 px-4 py-3 sm:gap-4 sm:px-6">
        <Logo />
        <div className="ml-auto"><ModelPicker models={models} value={model} onChange={onModel} /></div>
        <nav className="flex items-center gap-1">
          {link("#/tim-kiem", "Tìm kiếm", Search, route === "search")}
          {link("#/tu-van", "Tư vấn AI", MessageCircleHeart, route === "advisor")}
        </nav>
      </div>
    </header>
  );
}

export function Footer({ health }) {
  return (
    <footer className="mt-24 border-t border-black/5 bg-sand/60">
      <div className="mx-auto grid max-w-6xl gap-8 px-4 py-12 sm:px-6 md:grid-cols-[1.2fr_1fr_1fr]">
        <div className="space-y-3">
          <Logo />
          <p className="max-w-sm text-sm leading-relaxed text-ink-soft">
            Tìm và tư vấn mua sắm bằng tiếng Việt và hình ảnh. Truy xuất đa phương thức kết hợp đồ thị tri thức (KG-RAG),
            nhánh chữ của SigLIP 2 được fine-tune trên dữ liệu Tiki.{" "}
            {health?.llm_remote
              ? `Tìm kiếm chạy trên máy chủ của đồ án; lời tư vấn do ${health.llm} viết, gọi qua API.`
              : "Chạy hoàn toàn trên máy, không gọi API bên ngoài."}
          </p>
        </div>
        <div className="space-y-2 text-sm">
          <p className="font-semibold">Đồ án môn học</p>
          <p className="text-ink-soft">Deep Learning cho Khoa học Dữ liệu</p>
          <p className="text-ink-soft">Trường Đại học Công nghệ Thông tin, ĐHQG-HCM</p>
        </div>
        <div className="space-y-2 text-sm">
          <p className="font-semibold">Thực hiện</p>
          <p className="text-ink-soft">Vũ Thiên An · MSSV 24520081</p>
          <p className="text-ink-soft">Khoa học Dữ liệu, khoá 2024–2028</p>
          {health && <p className="text-xs text-ink-soft/80">{health.products.toLocaleString("vi-VN")} sản phẩm trong kho · LLM: {health.llm}{health.llm_remote ? " (API)" : " (cục bộ)"} · ViSeek v4</p>}
        </div>
      </div>
      <p className="border-t border-black/5 px-4 py-4 text-center text-xs text-ink-soft/80">
        Demo học thuật. Dữ liệu sản phẩm thu thập từ Tiki; mọi liên kết dẫn về Tiki. Không phải trang chính thức của Tiki.
      </p>
    </footer>
  );
}
