import { AlertTriangle, ScanSearch } from "lucide-react";
import SearchBox from "../components/SearchBox";
import ProductCard from "../components/ProductCard";
import { modelLabel } from "../components/ModelPicker";

function Banner({ tone = "info", children }) {
  const cls = tone === "warn" ? "border-clay/30 bg-clay-soft text-[#7a4a22]" : "border-teal/20 bg-mist text-teal-dark";
  return <div className={`fade-up flex gap-3 rounded-2xl border px-5 py-4 text-sm leading-relaxed ${cls}`}>{children}</div>;
}

export default function Results({ query, state, onSearch, onOpen, models }) {
  const { loading, result: r, error } = state;
  return (
    <main className="mx-auto max-w-6xl px-4 pt-8 sm:px-6">
      <div className="mx-auto max-w-3xl">
        <SearchBox size="md" initialText={query.text} initialImage={query.image} onSearch={onSearch} loading={loading} />
      </div>

      <div className="mt-8 space-y-4">
        {loading && (
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
            {Array.from({ length: 8 }).map((_, i) => <div key={i} className="aspect-[3/4] animate-pulse rounded-2xl bg-sand" />)}
          </div>
        )}
        {error && <Banner tone="warn"><AlertTriangle size={18} className="shrink-0" />{error}</Banner>}
        {!loading && r?.rejected && <Banner tone="warn"><AlertTriangle size={18} className="shrink-0" />{r.summary}</Banner>}
        {!loading && r && !r.rejected && (
          <>
            {r.photo && !r.photo.is_product && (
              <Banner tone="warn"><AlertTriangle size={18} className="shrink-0" />
                Ảnh này có vẻ không phải ảnh sản phẩm (giống {r.photo.junk_label_vi}). Kết quả bên dưới có thể không liên quan.</Banner>
            )}
            {r.novelty?.is_novel && r.photo?.is_product && (
              <Banner><ScanSearch size={18} className="shrink-0" />
                Ảnh này không giống rõ rệt sản phẩm nào trong kho (độ giống cao nhất {r.novelty.top1.toFixed(2)}). Có thể kho chưa có
                sản phẩm này, hoặc ảnh chụp khác nhiều ảnh sản phẩm. Dưới đây là các sản phẩm gần nhất.</Banner>
            )}
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <p className="max-w-3xl text-sm text-ink-soft">{r.summary}</p>
              <p className="text-xs text-ink-soft/70">
                {r.model ? `Model ${modelLabel(models, r.model)} · ` : ""}{r.ms} ms{r.novelty ? ` · độ giống ảnh cao nhất ${r.novelty.top1.toFixed(2)}` : ""}
              </p>
            </div>
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
              {r.items.map((p) => <ProductCard key={p.idx} p={p} onOpen={(i) => onOpen(i, p.reasons)} />)}
            </div>
            {!!r.related?.length && (
              <section className="pt-10">
                <h2 className="font-display text-2xl">Có thể bạn cũng quan tâm</h2>
                <p className="mb-4 text-sm text-ink-soft">Gợi ý từ đồ thị tri thức, xuất phát từ kết quả đầu tiên.</p>
                <div className="no-scrollbar -mx-4 flex gap-3 overflow-x-auto px-4 pb-2">
                  {r.related.map((p) => <div key={p.idx} className="w-44 shrink-0"><ProductCard p={p} compact onOpen={onOpen} /></div>)}
                </div>
              </section>
            )}
          </>
        )}
        {!loading && !r && !error && (
          <p className="pt-10 text-center text-ink-soft">Nhập mô tả hoặc thả một tấm ảnh vào ô tìm kiếm phía trên.</p>
        )}
      </div>
    </main>
  );
}
