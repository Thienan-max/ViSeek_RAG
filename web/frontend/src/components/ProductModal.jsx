import { useEffect, useState } from "react";
import { ExternalLink, Network, Star, X } from "lucide-react";
import { getProduct } from "../api";
import ProductCard, { Img, fmtSold } from "./ProductCard";

// Chi tiết sản phẩm + "đồ thị tri thức" của nó (các bộ ba KG) + sản phẩm liên quan đi theo cạnh đồ thị.
export default function ProductModal({ idx, reasons, onClose, onOpen }) {
  const [p, setP] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    setP(null); setErr(null);
    getProduct(idx).then(setP).catch((e) => setErr(e.message));
  }, [idx]);
  useEffect(() => {
    const k = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("keydown", k); document.body.style.overflow = ""; };
  }, [onClose]);

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-ink/40 p-3 backdrop-blur-sm sm:p-8" onClick={onClose}>
      <div className="fade-up relative w-full max-w-5xl rounded-3xl bg-cream shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <button onClick={onClose} aria-label="Đóng" className="absolute right-4 top-4 z-10 grid h-9 w-9 place-items-center rounded-full bg-white shadow hover:bg-sand">
          <X size={18} />
        </button>
        {err && <p className="p-10 text-center text-clay">{err}</p>}
        {!p && !err && <p className="p-16 text-center text-ink-soft">Đang tải…</p>}
        {p && (
          <div className="p-5 sm:p-8">
            <div className="grid gap-8 md:grid-cols-[1fr_1.15fr]">
              <div className="aspect-square overflow-hidden rounded-2xl border border-black/5 bg-white p-6">
                <Img src={p.image} alt={p.name} className="h-full w-full" />
              </div>
              <div className="flex flex-col gap-4">
                <p className="text-xs uppercase tracking-[.18em] text-teal">{p.category_path.join(" · ")}</p>
                <h2 className="font-display text-2xl leading-tight sm:text-3xl">{p.name}</h2>
                <div className="flex flex-wrap items-center gap-3 text-sm text-ink-soft">
                  {p.rating && p.reviews > 0 && (
                    <span className="flex items-center gap-1"><Star size={14} className="fill-amber-400 text-amber-400" />
                      {p.rating.toFixed(1)} ({p.reviews.toLocaleString("vi-VN")} đánh giá)</span>
                  )}
                  {p.sold > 0 && <span>Đã bán {fmtSold(p.sold)}</span>}
                </div>
                <div className="flex items-baseline gap-3">
                  <span className="text-3xl font-semibold text-teal-dark">{p.price_text}</span>
                  {p.discount_rate >= 10 && (
                    <><span className="text-ink-soft/70 line-through">{p.original_price.toLocaleString("vi-VN")}₫</span>
                      <span className="rounded-full bg-clay px-2 py-0.5 text-xs font-semibold text-white">-{Math.round(p.discount_rate)}%</span></>
                  )}
                </div>
                {!!reasons?.length && (
                  <div className="rounded-2xl bg-mist/70 p-4">
                    <p className="mb-1.5 text-sm font-semibold text-teal-dark">Vì sao ViSeek gợi ý</p>
                    <ul className="list-disc space-y-1 pl-5 text-sm text-ink-soft">{reasons.map((r) => <li key={r}>{r}</li>)}</ul>
                  </div>
                )}
                <div className="rounded-2xl border border-black/5 bg-white p-4">
                  <p className="mb-3 flex items-center gap-2 text-sm font-semibold"><Network size={16} className="text-teal" />Đồ thị tri thức của sản phẩm</p>
                  <div className="space-y-2">
                    {p.triples.map((t) => (
                      <div key={t.rel} className="flex flex-wrap items-center gap-2 text-sm">
                        <span className="rounded-full bg-sand px-2.5 py-1 text-xs text-ink-soft">sản phẩm này</span>
                        <span className="text-xs font-medium text-clay">— {t.rel} →</span>
                        <span className="rounded-full bg-mist px-2.5 py-1 text-xs font-medium text-teal-dark">{t.value}</span>
                      </div>
                    ))}
                  </div>
                </div>
                {p.url ? (
                  <a href={p.url} target="_blank" rel="noopener noreferrer"
                    className="inline-flex w-fit items-center gap-2 rounded-full bg-teal px-6 py-3 text-sm font-medium text-white hover:bg-teal-dark">
                    Xem trên Tiki <ExternalLink size={15} />
                  </a>
                ) : <p className="text-sm text-ink-soft">Sản phẩm do người dùng đề xuất, chưa có trên Tiki.</p>}
              </div>
            </div>
            {!!p.related.length && (
              <div className="mt-10">
                <h3 className="font-display text-xl">Liên quan qua đồ thị tri thức</h3>
                <p className="mb-4 text-sm text-ink-soft">Đi theo cạnh của đồ thị: cùng danh mục, rồi cùng thương hiệu.</p>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {p.related.map((r) => <ProductCard key={r.idx} p={r} compact onOpen={onOpen} />)}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
