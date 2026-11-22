# -*- coding: utf-8 -*-
"""Sinh kaggle/v4_encode.ipynb từ kaggle/v4_encode.py (nhúng nguyên script vào notebook, khỏi tải nhiều file).

    python -X utf8 kaggle/build_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "v4_encode.py"), encoding="utf-8").read()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ViSeek v4: mã hoá zero-shot cho 4 encoder\n\n"
       "Cài đặt notebook (panel bên phải): **Accelerator = GPU T4**, **Internet = On**, "
       "**Add Input** = dataset `kaggle_v4.zip` (có `tiki_final.jsonl`, `images/`, `split.json`).\n\n"
       "1. Chạy lần lượt tới ô **Chạy thử 256 sản phẩm**, xem log không lỗi.\n"
       "2. Bấm **Save Version → Save & Run All** để chạy toàn bộ ở chế độ nền.\n"
       "3. Khi xong, tải `v4_embeddings.zip` ở tab **Output**."),
    # timm 1.0.24: bản mới hơn từ chối tên "timm/vit_base_patch16_dinov3..." mà ViSigLIP-OT dùng (đã thử 1.0.30 lỗi)
    code('!pip install -q "transformers==4.57.6" "open_clip_torch==3.3.0" "timm==1.0.24" sentencepiece'),
    code("%%writefile v4_encode.py\n" + script),
    code("import glob, os\n"
         "DATA = os.path.dirname(glob.glob('/kaggle/input/**/tiki_final.jsonl', recursive=True)[0])\n"
         "print(DATA, len(os.listdir(os.path.join(DATA, 'images'))), 'ảnh')\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## Chạy thử 256 sản phẩm (khoảng vài phút, phần lớn là tải trọng số)"),
    code("!python v4_encode.py --data $DATA --out /kaggle/working/smoke --limit 256"),
    md("## Chạy toàn bộ 57.031 sản phẩm"),
    code("!python v4_encode.py --data $DATA --out /kaggle/working/v4"),
    code("import json, shutil\n"
         "for m in ['laion', 'clip', 'siglip2', 'visiglip', 'mt', 'clip_en']:\n"
         "    p = f'/kaggle/working/v4/{m}/meta.json'\n"
         "    if os.path.exists(p):\n"
         "        d = json.load(open(p))\n"
         "        print(m, {k: d.get(k) for k in ('n', 'dim', 'params_total', 'image_s', 'text_s', 'seconds', 'check_orig')})\n"
         "shutil.rmtree('/kaggle/working/smoke', ignore_errors=True)\n"
         "shutil.make_archive('/kaggle/working/v4_embeddings', 'zip', '/kaggle/working/v4')\n"
         "print(os.path.getsize('/kaggle/working/v4_embeddings.zip') / 2**20, 'MB')"),
]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
out = os.path.join(HERE, "v4_encode.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ghi", out)
