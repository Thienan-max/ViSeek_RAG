# -*- coding: utf-8 -*-
"""Sinh kaggle/v4_finetune.ipynb từ kaggle/v4_finetune.py (nhúng nguyên script vào notebook).

    python -X utf8 kaggle/build_notebook_ft.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "v4_finetune.py"), encoding="utf-8").read()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ViSeek v4: fine-tune LiT cùng công thức cho LAION XLM-R và SigLIP 2\n\n"
       "Cài đặt (panel bên phải): **Accelerator = GPU T4**, **Internet = On**. **Add Input** hai thứ:\n"
       "- dataset **DS201_data_tiki** (lấy `tiki_final.jsonl`, `split.json`)\n"
       "- dataset embedding tải lên từ `data/kaggle_v4_emb.zip` (có `laion/` và `siglip2/`: img, txt_orig, txt_noacc)\n\n"
       "1. Chạy lần lượt tới hết ô **Chạy thử**, xem log không lỗi.\n"
       "2. Chạy ô **Chạy thật** (2 mô hình × 3 seed).\n"
       "3. Chạy ô cuối, tải `v4_ft_results.zip`."),
    code('!pip install -q "transformers==4.57.6" "open_clip_torch==3.3.0" "timm==1.0.24" sentencepiece'),
    code("%%writefile v4_finetune.py\n" + script),
    code("import glob, os\n"
         "DATA = os.path.dirname(glob.glob('/kaggle/input/**/split.json', recursive=True)[0])\n"
         "# embedding có thể nằm ở bất kỳ cấp nào -> gom về /tmp/emb/<model> bằng symlink\n"
         "EMB = '/tmp/emb'; os.makedirs(EMB, exist_ok=True)\n"
         "for m in ('laion', 'siglip2'):\n"
         "    src = glob.glob(f'/kaggle/input/**/{m}/img.npy', recursive=True)\n"
         "    assert src, f'không thấy {m}/img.npy: kiểm tra đã Add Input dataset embedding chưa'\n"
         "    if not os.path.exists(f'{EMB}/{m}'): os.symlink(os.path.dirname(src[0]), f'{EMB}/{m}')\n"
         "print('DATA =', DATA, os.listdir(DATA)[:5]); print('EMB =', EMB, os.listdir(EMB))\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## Chạy thử: 20 bước mỗi mô hình (kiểm tra cos với v4_encode, tốc độ, bộ nhớ GPU)"),
    code("!python v4_finetune.py --data $DATA --emb $EMB --out /kaggle/working/smoke --seeds 0 --max_steps 20 --eval_every 10"),
    md("## Chạy thật: LAION và SigLIP 2, seed 0, 1, 2 (xen kẽ theo seed)"),
    code("!python v4_finetune.py --data $DATA --emb $EMB --out /kaggle/working/ft"),
    code("import glob, json, os, shutil, zipfile\n"
         "shutil.rmtree('/kaggle/working/smoke', ignore_errors=True)\n"
         "for d in sorted(glob.glob('/kaggle/working/ft/*/log.json')):\n"
         "    L = json.load(open(d)); f = L['final_val']\n"
         "    print(f\"{L['model']:8s} s{L['seed']}  val R@1 {f['orig']['R@1']:.2f} / bỏ dấu {f['noacc']['R@1']:.2f}  \"\n"
         "          f\"(zero-shot {L['zero_shot_val']['orig']['R@1']:.2f})  bước {L['best_step']}  {L['train_min']:.1f} phút\")\n"
         "# chỉ nén vector + log (nhỏ); top.pt (trọng số) để lại, cần thì tải riêng\n"
         "with zipfile.ZipFile('/kaggle/working/v4_ft_results.zip', 'w') as z:\n"
         "    for p in glob.glob('/kaggle/working/ft/*/*'):\n"
         "        if not p.endswith('.pt'): z.write(p, os.path.relpath(p, '/kaggle/working'))\n"
         "print(os.path.getsize('/kaggle/working/v4_ft_results.zip') / 2**20, 'MB')"),
]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
out = os.path.join(HERE, "v4_finetune.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ghi", out)
