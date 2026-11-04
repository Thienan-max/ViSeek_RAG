# -*- coding: utf-8 -*-
"""BM25 trên tên sản phẩm tiếng Việt, bằng ma trận thưa (scipy).

Tách từ cho thương mại điện tử tiếng Việt:
  - hạ chữ thường, BỎ DẤU (đ->d) để người dùng gõ không dấu vẫn khớp
  - mã model giữ nguyên ("m650") và tách thêm ở ranh giới chữ-số ("m", "650")
  - thêm bigram các âm tiết liền nhau ("chuot_khong") để ưu tiên cụm từ
"""
import re
import unicodedata

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer


def strip_accents(s):
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def tokenize(s):
    t = re.findall(r"[a-z0-9]+", strip_accents(s))
    out = list(t)
    for w in t:
        parts = re.findall(r"[a-z]+|\d+", w)
        if len(parts) > 1:
            out += parts
    out += [a + "_" + b for a, b in zip(t, t[1:])]
    return out


class BM25Index:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.cv = CountVectorizer(analyzer=tokenize, dtype=np.float32)
        tf = self.cv.fit_transform(docs).tocsr()          # docs x vocab
        n = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean()
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * dl[tf.row] / avg)
        w = tf.data * (k1 + 1) / denom * idf[tf.col]
        self.W = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        self.vocab = self.cv.vocabulary_
        self.n = n

    def score_docs(self, query, docs):
        """Điểm BM25 của truy vấn cho một danh sách tài liệu cho trước."""
        ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not ids or len(docs) == 0:
            return np.zeros(len(docs), dtype=np.float32)
        return np.asarray(self.W[list(docs)][:, ids].sum(axis=1)).ravel()

    def search(self, query, n=50):
        """Trả về [(chỉ số tài liệu, điểm)] giảm dần; rỗng nếu không từ nào có trong từ điển."""
        ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not ids:
            return []
        score = np.asarray(self.W[:, ids].sum(axis=1)).ravel()
        n = min(n, int((score > 0).sum()))
        if n == 0:
            return []
        top = np.argpartition(-score, n - 1)[:n]
        top = top[np.argsort(-score[top])]
        return [(int(j), float(score[j])) for j in top]
