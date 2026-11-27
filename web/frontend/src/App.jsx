import { useCallback, useEffect, useRef, useState } from "react";
import { getCategories, getHealth, getModels, search } from "./api";
import { Footer, Header } from "./components/Layout";
import ProductModal from "./components/ProductModal";
import Home from "./pages/Home";
import Results from "./pages/Results";
import Advisor from "./pages/Advisor";

// Điều hướng bằng hash (#/, #/tim-kiem, #/tu-van): không cần thư viện router.
const routeOf = (h) => (h.startsWith("#/tu-van") ? "advisor" : h.startsWith("#/tim-kiem") ? "search" : "home");
export const qParam = (h) => new URLSearchParams(h.split("?")[1] || "").get("q") || "";
const mParam = (h) => new URLSearchParams(h.split("?")[1] || "").get("m") || "";
const cParam = (h) => new URLSearchParams(h.split("?")[1] || "").get("c") || "";
const MODEL_KEY = "viseek.model";
const loadModel = () => { try { return localStorage.getItem(MODEL_KEY) || ""; } catch { return ""; } };
const saveModel = (m) => { try { localStorage.setItem(MODEL_KEY, m); } catch { /* chế độ riêng tư: bỏ qua */ } };
// link chia sẻ được: #/tim-kiem?q=...&m=<model>, hoặc #/tim-kiem?c=<mã nhóm ngành hàng>
const searchHash = (text, image, model, cat = "") => {
  const p = new URLSearchParams();
  if (cat) p.set("c", cat);
  else if (text && !image) p.set("q", text);
  if (model) p.set("m", model);
  const s = p.toString();
  return s ? `#/tim-kiem?${s}` : "#/tim-kiem";
};

export default function App() {
  const [route, setRoute] = useState(routeOf(location.hash));
  const [cats, setCats] = useState([]);
  const [health, setHealth] = useState(null);
  const [query, setQuery] = useState({ text: "", image: null });
  const [state, setState] = useState({ loading: false, result: null, error: null });
  const [modal, setModal] = useState(null); // { idx, reasons }
  const [models, setModels] = useState([]);
  // model chữ: theo link (?m=) > lựa chọn lần trước > mặc định máy chủ (rỗng)
  const [model, setModelState] = useState(mParam(location.hash) || loadModel());
  const modelRef = useRef(model);
  const queryRef = useRef(query);

  const runSearch = useCallback(async ({ text = "", image = null, cat = "" }, m = modelRef.current) => {
    setQuery({ text, image, cat }); queryRef.current = { text, image, cat };
    const target = searchHash(text, image, m, cat);
    if (location.hash !== target) {
      // từ trang khác sang: thêm vào lịch sử (nút Back quay lại được); đang ở trang kết quả: chỉ thay URL
      if (location.hash.split("?")[0] === "#/tim-kiem") history.replaceState(null, "", target);
      else history.pushState(null, "", target);
    }
    setRoute("search");
    setState({ loading: true, result: null, error: null });
    try {
      setState({ loading: false, result: await search({ text, image, model: m, cat }), error: null });
    } catch (e) {
      setState({ loading: false, result: null, error: e.message });
    }
  }, []);

  useEffect(() => {
    const f = () => { setRoute(routeOf(location.hash)); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", f);
    getCategories().then(setCats).catch(() => {});
    getHealth().then(setHealth).catch(() => {});
    getModels().then((ms) => {
      setModels(ms);
      if (!ms.some((x) => x.id === modelRef.current)) { // chưa chọn / model không còn: lấy mặc định
        const d = (ms.find((x) => x.default) || ms[0])?.id || "";
        modelRef.current = d; setModelState(d);
      }
    }).catch(() => {});
    const q = qParam(location.hash), c = cParam(location.hash);
    if ((q || c) && routeOf(location.hash) === "search") runSearch({ text: q, cat: c });
    return () => window.removeEventListener("hashchange", f);
  }, [runSearch]);

  const open = useCallback((idx, reasons) => setModal({ idx, reasons }), []);

  // đổi model: đang ở trang kết quả thì tìm lại ngay cùng truy vấn (kể cả ảnh) để so sánh trực tiếp
  const changeModel = useCallback((m) => {
    if (m === modelRef.current) return;
    modelRef.current = m; setModelState(m); saveModel(m);
    const q = queryRef.current;
    if (routeOf(location.hash) === "search" && (q.text || q.image) && !q.cat) runSearch(q, m);
    else if (routeOf(location.hash) === "search" && !q.cat) history.replaceState(null, "", searchHash("", null, m));
  }, [runSearch]);

  return (
    <div className="flex min-h-screen flex-col">
      <Header route={route} models={models} model={model} onModel={changeModel} />
      <div className="flex-1">
        {route === "home" && <Home cats={cats} onSearch={runSearch} loading={state.loading} />}
        {route === "search" && <Results query={query} state={state} onSearch={runSearch} onOpen={open} models={models} />}
        {route === "advisor" && <Advisor onOpen={open} initialQuery={qParam(location.hash)} model={model} models={models} health={health} />}
      </div>
      <Footer health={health} />
      {modal && <ProductModal idx={modal.idx} reasons={modal.reasons} onClose={() => setModal(null)} onOpen={(i) => setModal({ idx: i })} />}
    </div>
  );
}
