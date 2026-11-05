import { useEffect, useRef, useState } from "react";
import { Camera, ImagePlus, Search, X } from "lucide-react";

// Ô tìm kiếm: chữ và/hoặc ảnh (bấm nút máy ảnh, kéo thả, hoặc dán Ctrl+V).
export default function SearchBox({ initialText = "", initialImage = null, onSearch, size = "lg", loading = false }) {
  const [text, setText] = useState(initialText);
  const [file, setFile] = useState(initialImage);
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);
  const inputRef = useRef(null);
  const cameraRef = useRef(null);
  const narrow = typeof window !== "undefined" && window.innerWidth < 640; // điện thoại: chữ gợi ý ngắn

  useEffect(() => setText(initialText), [initialText]);
  useEffect(() => setFile(initialImage), [initialImage]);
  useEffect(() => {
    if (!file) return setPreview(null);
    const u = URL.createObjectURL(file);
    setPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  const pick = (f) => f && f.type.startsWith("image/") && setFile(f);
  const submit = (e) => {
    e?.preventDefault();
    if (!text.trim() && !file) return;
    onSearch({ text: text.trim(), image: file });
  };
  const big = size === "lg";

  return (
    <form
      onSubmit={submit}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); }}
      onPaste={(e) => pick([...e.clipboardData.files].find((f) => f.type.startsWith("image/")))}
      className={`flex items-center gap-2 rounded-full border bg-white transition-shadow ${
        drag ? "border-teal ring-4 ring-teal/15" : "border-black/10 shadow-[0_6px_24px_-12px_rgba(29,43,44,.35)]"
      } ${big ? "p-2 pl-5" : "p-1.5 pl-4"}`}
    >
      <Search className="hidden shrink-0 text-ink-soft sm:block" size={big ? 20 : 17} />
      {preview && (
        <span className="relative shrink-0">
          <img src={preview} alt="Ảnh tìm kiếm" className={`${big ? "h-10 w-10" : "h-8 w-8"} rounded-lg object-cover`} />
          <button type="button" onClick={() => setFile(null)} aria-label="Bỏ ảnh"
            className="absolute -right-1.5 -top-1.5 grid h-4 w-4 place-items-center rounded-full bg-ink text-white">
            <X size={10} />
          </button>
        </span>
      )}
      <input
        value={text}
        onChange={(e) => setText(e.target.value)}
        maxLength={200}
        placeholder={narrow ? (file ? "Thêm mô tả…" : "Tìm gì? vd: nồi chiên 5 lít")
          : file ? "Thêm mô tả (không bắt buộc), ví dụ: màu nâu" : "Bạn muốn tìm gì? ví dụ: nồi chiên không dầu 5 lít"}
        className={`min-w-0 flex-1 bg-transparent outline-none placeholder:text-ink-soft/60 ${big ? "text-base" : "text-sm"}`}
      />
      {/* Hai cách đưa ảnh: chụp ngay (capture mở thẳng camera sau trên điện thoại) hoặc chọn từ thư viện.
          Trên máy tính capture bị bỏ qua, cả hai đều mở hộp chọn file. Không cần HTTPS hay quyền camera. */}
      <input ref={cameraRef} type="file" accept="image/*" capture="environment" hidden
        onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
      <input ref={inputRef} type="file" accept="image/*" hidden
        onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }} />
      <button type="button" onClick={() => cameraRef.current?.click()} title="Chụp ảnh để tìm" aria-label="Chụp ảnh để tìm"
        className={`grid shrink-0 place-items-center rounded-full text-teal hover:bg-mist ${big ? "h-11 w-11" : "h-9 w-9"}`}>
        <Camera size={big ? 21 : 18} />
      </button>
      <button type="button" onClick={() => inputRef.current?.click()} title="Chọn ảnh từ thư viện" aria-label="Chọn ảnh từ thư viện"
        className={`-ml-2 grid shrink-0 place-items-center rounded-full text-teal hover:bg-mist ${big ? "h-11 w-11" : "h-9 w-9"}`}>
        <ImagePlus size={big ? 21 : 18} />
      </button>
      <button type="submit" disabled={loading}
        className={`shrink-0 rounded-full bg-teal font-medium text-white hover:bg-teal-dark disabled:opacity-60 ${
          big ? "px-4 py-3 text-sm sm:px-6" : "px-4 py-2 text-xs"}`}>
        {loading ? "Đang tìm…" : "Tìm"}
      </button>
    </form>
  );
}
