import { Star } from "lucide-react";

export const fmtSold = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1).replace(".", ",")}k` : `${n}`);

export function Img({ src, alt, className = "" }) {
  return (
    <img src={src} alt={alt} loading="lazy" referrerPolicy="no-referrer"
      onError={(e) => { e.currentTarget.style.visibility = "hidden"; }}
      className={`bg-white object-contain ${className}`} />
  );
}

// Thẻ sản phẩm dùng chung cho kết quả tìm kiếm, tư vấn và sản phẩm liên quan.
export default function ProductCard({ p, onOpen, compact = false }) {
  // lý do có thông tin riêng cho từng thẻ (bỏ "Khớp nhất…" và dòng danh mục vốn lặp lại ở mọi thẻ)
  const reason = p.reasons?.find((r) => !r.startsWith("Khớp nhất") && !r.startsWith("Thuộc danh mục"));
  return (
    <button onClick={() => onOpen?.(p.idx)}
      className="group fade-up flex h-full flex-col overflow-hidden rounded-2xl border border-black/5 bg-white text-left transition hover:-translate-y-0.5 hover:shadow-[0_14px_30px_-18px_rgba(29,43,44,.45)]">
      <div className="relative aspect-square w-full overflow-hidden bg-white p-3">
        <Img src={p.image} alt={p.name} className="h-full w-full transition duration-300 group-hover:scale-[1.03]" />
        {p.discount_rate >= 10 && (
          <span className="absolute left-2 top-2 rounded-full bg-clay px-2 py-0.5 text-[11px] font-semibold text-white">-{Math.round(p.discount_rate)}%</span>
        )}
        {p.user_added && (
          <span className="absolute right-2 top-2 rounded-full bg-emerald-600 px-2 py-0.5 text-[11px] font-semibold text-white">Người dùng đề xuất</span>
        )}
      </div>
      <div className={`flex flex-1 flex-col gap-1.5 border-t border-black/5 ${compact ? "p-3" : "p-4"}`}>
        {!!p.labels?.length && (
          <div className="flex flex-wrap gap-1">
            {p.labels.map((l) => (
              <span key={l} className="rounded-full bg-mist px-2 py-0.5 text-[11px] font-medium text-teal-dark">{l}</span>
            ))}
          </div>
        )}
        <p className={`line-clamp-2 font-medium leading-snug ${compact ? "text-[13px]" : "text-sm"}`}>{p.name}</p>
        <div className="mt-auto flex flex-wrap items-baseline gap-x-2 pt-1">
          <span className={`font-semibold text-teal-dark ${compact ? "text-sm" : "text-base"}`}>{p.price_text}</span>
          {p.discount_rate >= 10 && p.original_price > p.price && (
            <span className="text-xs text-ink-soft/70 line-through">{p.original_price.toLocaleString("vi-VN")}₫</span>
          )}
        </div>
        <div className="flex items-center gap-2 text-xs text-ink-soft">
          {p.rating && p.reviews > 0 && (
            <span className="flex items-center gap-0.5"><Star size={12} className="fill-amber-400 text-amber-400" />{p.rating.toFixed(1)}</span>
          )}
          {p.sold > 0 && <span>Đã bán {fmtSold(p.sold)}</span>}
          {!compact && <span className="ml-auto truncate">{p.category}</span>}
        </div>
        {!compact && reason && <p className="line-clamp-2 text-xs text-ink-soft">{reason}</p>}
        {p.why && <p className="text-xs text-teal">{p.why}</p>}
      </div>
    </button>
  );
}
