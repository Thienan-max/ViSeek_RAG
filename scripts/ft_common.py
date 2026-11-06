# -*- coding: utf-8 -*-
"""Phần dùng chung cho fine-tune nhánh chữ (khoá nhánh ảnh, kiểu LiT).

Ý tưởng tăng tốc trên CPU: K layer cuối của XLM-R được huấn luyện, (12-K) layer đầu khoá cứng.
Vì layer khoá không đổi, ta tính trước hidden state đầu vào layer (12-K) cho mọi tên sản phẩm
một lần (cache fp16), mỗi bước train chỉ chạy K layer cuối + pooler + proj.
Đã kiểm: cache fp16 + chạy tiếp K layer cho cos >= 0.9999997 so với encode_text đầy đủ.
"""
import json, os

import numpy as np, open_clip, torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FT_DIR = os.path.join(ROOT, "data", "finetune")
ARCH, PRETRAINED = "xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"
PAD = 1  # pad_token_id của XLM-R
N_LAYERS = 12


def load_rows():
    return [json.loads(l) for l in open(os.path.join(ROOT, "data", "processed", "tiki_final.jsonl"), encoding="utf-8") if l.strip()]


def load_model():
    model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(ARCH)


def tokenize(tok, texts):
    ids = tok(texts)
    return ids[:, : int((ids != PAD).sum(1).max())]


def ext_mask(model, am, h):
    """Mask 4 chiều đúng kiểu transformers dùng bên trong XLMRobertaModel."""
    m = model.text.transformer._create_attention_masks(attention_mask=am, encoder_attention_mask=None,
                                                       embedding_output=h, encoder_hidden_states=None, past_key_values=None)
    return m[0] if isinstance(m, tuple) else m


class _O:  # MeanPooler của open_clip đọc .last_hidden_state
    def __init__(self, x): self.last_hidden_state = x


def run_top(model, h, am, start):
    """Chạy layer [start..11] + pooler + proj từ hidden state h; trả vector đã chuẩn hoá."""
    t = model.text
    mask = ext_mask(model, am, h)
    x = h
    for layer in t.transformer.encoder.layer[start:]:
        x = layer(x, attention_mask=mask)
        x = x[0] if isinstance(x, tuple) else x
    return F.normalize(t.proj(t.pooler(_O(x), am)), dim=-1)


def leaf_of(row):
    return row["primary_category_path"].split("/")[-1]


def top_of(row):
    p = row["primary_category_path"].split("/")
    return p[2] if len(p) > 2 else p[-1]  # nhóm cấp 2 (27 nhóm) như kg.py


class HiddenCache:
    """Cache ragged: flat [tổng token, 768] fp16 + offsets; ids để dựng attention mask."""

    def __init__(self, prefix):
        self.h = np.load(prefix + "_h.npy", mmap_mode="r")
        self.off = np.load(prefix + "_off.npy")
        self.len = np.diff(self.off)

    def batch(self, idx):
        L = int(self.len[idx].max())
        h = np.zeros((len(idx), L, self.h.shape[1]), dtype=np.float32)
        am = np.zeros((len(idx), L), dtype=np.int64)
        for k, i in enumerate(idx):
            a, b = self.off[i], self.off[i + 1]
            h[k, : b - a] = self.h[a:b]; am[k, : b - a] = 1
        return torch.from_numpy(h), torch.from_numpy(am)
