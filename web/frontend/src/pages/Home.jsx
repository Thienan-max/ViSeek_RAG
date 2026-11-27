import { useState } from "react";
import { ArrowRight, Images, Network, ScanSearch } from "lucide-react";
import SearchBox from "../components/SearchBox";
import { Img } from "../components/ProductCard";

const QUICK = ["nồi chiên không dầu 5 lít", "chuột logitech m650", "giày boots nam da bò", "bình giữ nhiệt 500ml"];

export default function Home({ cats, onSearch, loading }) {
  const [showAll, setShowAll] = useState(false);
  const hero = cats.slice(0, 3);
  const shown = showAll ? cats : cats.slice(0, 12);

  return (
    <main>
      {/* Hero */}
      <section className="mx-auto max-w-6xl px-4 pt-6 sm:px-6">
        <div className="relative overflow-hidden rounded-[2rem] bg-sand px-6 py-12 sm:px-12 sm:py-16">
          <div className="pointer-events-none absolute -right-24 -top-24 h-80 w-80 rounded-full bg-mist" />
          <div className="pointer-events-none absolute -bottom-28 right-40 h-56 w-56 rounded-full bg-clay-soft" />
          {/* grid-cols-1 = minmax(0,1fr): không có nó cột tự giãn theo nội dung và tràn ngang trên điện thoại */}
          <div className="relative grid grid-cols-1 items-center gap-10 lg:grid-cols-[1.25fr_1fr]">
            <div className="min-w-0 space-y-6">
              <p className="text-xs font-medium uppercase tracking-[.25em] text-teal">Tiếng Việt · Hình ảnh · Đồ thị tri thức</p>
              <h1 className="font-display text-4xl leading-[1.28] sm:text-6xl sm:leading-[1.22]">
                Tìm đồ bằng <i className="text-teal">chữ</i>, bằng <i className="text-clay">ảnh</i>, bằng tiếng Việt.
              </h1>
              <p className="max-w-xl text-ink-soft">
                Gõ như bạn vẫn nói, kể cả không dấu, hoặc thả một tấm ảnh vào. ViSeek tìm trong
                <b className="text-ink"> 57.031 sản phẩm</b> và nói rõ vì sao gợi ý.
              </p>
              <SearchBox onSearch={onSearch} loading={loading} />
              <div className="flex flex-wrap gap-2">
                {QUICK.map((q) => (
                  <button key={q} onClick={() => onSearch({ text: q })}
                    className="rounded-full border border-black/10 bg-white/70 px-3.5 py-1.5 text-xs text-ink-soft hover:border-teal hover:text-teal">
                    {q}
                  </button>
                ))}
              </div>
            </div>
            <div className="relative mx-auto hidden h-80 w-80 lg:block">
              {hero.map((c, i) => (
                <div key={c.id} className={`absolute overflow-hidden rounded-full border-[6px] border-cream bg-white shadow-xl ${
                  ["left-0 top-6 h-52 w-52", "right-0 top-0 h-36 w-36", "bottom-0 right-8 h-40 w-40"][i]}`}>
                  <Img src={c.image} alt={c.name} className="h-full w-full p-4" />
                </div>
              ))}
              <span className="absolute -bottom-2 left-6 rounded-full bg-teal px-4 py-2 text-xs font-semibold tracking-wider text-white">ĐANG CÓ TRONG KHO</span>
            </div>
          </div>
        </div>
      </section>

      {/* Danh mục */}
      <section className="mx-auto max-w-6xl px-4 pt-16 sm:px-6">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-x-4 gap-y-1">
          <div>
            <h2 className="mb-1.5 font-display text-3xl leading-snug">Khám phá theo ngành hàng</h2>
            <p className="text-sm text-ink-soft">{cats.length} nhóm ngành gốc trong đồ thị tri thức</p>
          </div>
          {cats.length > 12 && (
            <button onClick={() => setShowAll((v) => !v)} className="text-sm font-medium text-teal hover:underline">
              {showAll ? "Thu gọn" : "Xem tất cả"}
            </button>
          )}
        </div>
        <div className="grid grid-cols-3 gap-x-4 gap-y-8 sm:grid-cols-4 lg:grid-cols-6">
          {shown.map((c) => (
            <button key={c.id} onClick={() => onSearch({ cat: c.id })} className="group flex flex-col items-center gap-3 text-center">
              <span className="block h-24 w-24 overflow-hidden rounded-full border border-black/5 bg-white shadow-sm transition group-hover:-translate-y-1 group-hover:shadow-lg sm:h-32 sm:w-32">
                <Img src={c.image} alt={c.name} className="h-full w-full p-3" />
              </span>
              <span className="text-[11px] font-semibold uppercase leading-tight tracking-wider">{c.name}</span>
              <span className="-mt-2 text-[11px] text-ink-soft">{c.count.toLocaleString("vi-VN")} sản phẩm</span>
            </button>
          ))}
        </div>
      </section>

      {/* Dải tư vấn */}
      <section className="mx-auto max-w-6xl px-4 pt-16 sm:px-6">
        <div className="flex flex-col items-center justify-between gap-5 rounded-3xl bg-teal px-8 py-8 text-white sm:flex-row">
          <p className="font-display text-2xl leading-snug sm:text-3xl">Chưa biết mua gì? Kể hoàn cảnh, ViSeek lo phần còn lại.</p>
          <a href="#/tu-van" className="flex shrink-0 items-center gap-2 rounded-full border-2 border-white px-6 py-2.5 text-sm font-semibold hover:bg-white hover:text-teal">
            Thử Tư vấn AI <ArrowRight size={16} />
          </a>
        </div>
      </section>

      {/* Cách hoạt động */}
      <section className="mx-auto max-w-6xl px-4 pt-20 sm:px-6">
        <h2 className="text-center font-display text-3xl leading-snug text-teal sm:text-4xl">Tìm trước, rồi mới trả lời</h2>
        <p className="mb-10 text-center text-sm uppercase tracking-[.2em] text-ink-soft">KG-RAG: truy xuất kết hợp đồ thị tri thức</p>
        <div className="grid gap-5 md:grid-cols-3">
          {[
            [ScanSearch, "Hiểu chữ và ảnh", "Mô hình đa ngôn ngữ đưa câu tiếng Việt và hình ảnh về cùng một không gian vector, không qua bước dịch."],
            [Images, "Tìm kết hợp", "Tìm theo nghĩa bằng vector (FAISS) và theo từ khoá (BM25) để khớp đúng mã model, dung tích như «5 lít»."],
            [Network, "Giải thích bằng đồ thị", "225.744 bộ ba quan hệ (danh mục, thương hiệu, gian hàng) dùng để xếp lại, kiểm tra và giải thích vì sao gợi ý."],
          ].map(([Icon, t, d], i) => (
            <div key={t} className="rounded-3xl border border-black/5 bg-white p-7">
              <div className="mb-5 flex items-center justify-between">
                <span className="grid h-12 w-12 place-items-center rounded-full bg-mist text-teal"><Icon size={22} /></span>
                <span className="font-display text-4xl text-sand">0{i + 1}</span>
              </div>
              <h3 className="mb-2 font-display text-xl">{t}</h3>
              <p className="text-sm leading-relaxed text-ink-soft">{d}</p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}
