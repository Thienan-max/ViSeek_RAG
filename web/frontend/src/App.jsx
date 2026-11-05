import { useCallback, useEffect, useState } from "react";
import { getCategories, getHealth, search } from "./api";
import { Footer, Header } from "./components/Layout";
import ProductModal from "./components/ProductModal";
import Home from "./pages/Home";
import Results from "./pages/Results";
import Advisor from "./pages/Advisor";

// Điều hướng bằng hash (#/, #/tim-kiem, #/tu-van): không cần thư viện router.
const routeOf = (h) => (h.startsWith("#/tu-van") ? "advisor" : h.startsWith("#/tim-kiem") ? "search" : "home");
export const qParam = (h) => new URLSearchParams(h.split("?")[1] || "").get("q") || "";

export default function App() {
  const [route, setRoute] = useState(routeOf(location.hash));
  const [cats, setCats] = useState([]);
  const [health, setHealth] = useState(null);
  const [query, setQuery] = useState({ text: "", image: null });
  const [state, setState] = useState({ loading: false, result: null, error: null });
  const [modal, setModal] = useState(null); // { idx, reasons }

  const runSearch = useCallback(async ({ text = "", image = null }) => {
    setQuery({ text, image });
    // link chia sẻ được: #/tim-kiem?q=... (chỉ với tìm bằng chữ)
    const target = text && !image ? `#/tim-kiem?q=${encodeURIComponent(text)}` : "#/tim-kiem";
    if (location.hash !== target) {
      // từ trang khác sang: thêm vào lịch sử (nút Back quay lại được); đang ở trang kết quả: chỉ thay URL
      if (location.hash.split("?")[0] === "#/tim-kiem") history.replaceState(null, "", target);
      else history.pushState(null, "", target);
    }
    setRoute("search");
    setState({ loading: true, result: null, error: null });
    try {
      setState({ loading: false, result: await search({ text, image }), error: null });
    } catch (e) {
      setState({ loading: false, result: null, error: e.message });
    }
  }, []);

  useEffect(() => {
    const f = () => { setRoute(routeOf(location.hash)); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", f);
    getCategories().then(setCats).catch(() => {});
    getHealth().then(setHealth).catch(() => {});
    const q = qParam(location.hash);
    if (q && routeOf(location.hash) === "search") runSearch({ text: q });
    return () => window.removeEventListener("hashchange", f);
  }, [runSearch]);

  const open = useCallback((idx, reasons) => setModal({ idx, reasons }), []);

  return (
    <div className="flex min-h-screen flex-col">
      <Header route={route} />
      <div className="flex-1">
        {route === "home" && <Home cats={cats} onSearch={runSearch} loading={state.loading} />}
        {route === "search" && <Results query={query} state={state} onSearch={runSearch} onOpen={open} />}
        {route === "advisor" && <Advisor onOpen={open} initialQuery={qParam(location.hash)} />}
      </div>
      <Footer health={health} />
      {modal && <ProductModal idx={modal.idx} reasons={modal.reasons} onClose={() => setModal(null)} onOpen={(i) => setModal({ idx: i })} />}
    </div>
  );
}
