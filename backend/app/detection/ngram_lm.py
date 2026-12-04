"""Compact count-based n-gram language models stored as sorted numpy arrays.

Two models (human / AI) are trained on the same vocabulary; the per-token log-likelihood
ratio between them is a perplexity-style signal that does not require a neural LM.
Interpolated Jelinek-Mercer smoothing; keys are integer-encoded n-grams.
"""
from __future__ import annotations

import numpy as np


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = ["<unk>", "<s>"] + tokens
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, toks: list[str]) -> np.ndarray:
        g = self.stoi.get
        return np.array([1] + [g(t, 0) for t in toks], dtype=np.int64)

    def __len__(self):
        return len(self.itos)


class NGramLM:
    def __init__(self, order: int, vsize: int, lambdas=None):
        self.order = order
        self.V = vsize
        self.lambdas = lambdas or {2: [0.6, 0.35, 0.05], 3: [0.5, 0.3, 0.15, 0.05], 4: [0.4, 0.3, 0.15, 0.1, 0.05]}[order]
        self.keys: dict[int, np.ndarray] = {}
        self.counts: dict[int, np.ndarray] = {}
        self.ctx_keys: dict[int, np.ndarray] = {}
        self.ctx_counts: dict[int, np.ndarray] = {}
        self.total = 0

    def _keys(self, ids: np.ndarray, n: int) -> np.ndarray:
        if len(ids) < n:
            return np.zeros(0, dtype=np.int64)
        k = np.zeros(len(ids) - n + 1, dtype=np.int64)
        for j in range(n):
            k = k * self.V + ids[j:len(ids) - n + 1 + j]
        return k

    def fit(self, seqs: list[np.ndarray], min_count: int = 1):
        for n in range(1, self.order + 1):
            allk = np.concatenate([self._keys(s, n) for s in seqs if len(s) >= n])
            u, c = np.unique(allk, return_counts=True)
            if n > 1 and min_count > 1:
                m = c >= min_count
                u, c = u[m], c[m]
            self.keys[n], self.counts[n] = u, c.astype(np.int32)
            if n == 1:
                self.total = int(c.sum())
        # context counts (n-1 grams that precede something)
        for n in range(2, self.order + 1):
            ctx = np.concatenate([self._keys(s[:-1], n - 1) for s in seqs if len(s) >= n])
            u, c = np.unique(ctx, return_counts=True)
            self.ctx_keys[n], self.ctx_counts[n] = u, c.astype(np.int32)
        return self

    @staticmethod
    def _lookup(keys, counts, q):
        if len(keys) == 0:
            return np.zeros(len(q))
        idx = np.searchsorted(keys, q)
        idx = np.clip(idx, 0, len(keys) - 1)
        hit = keys[idx] == q
        return np.where(hit, counts[idx], 0).astype(float)

    def token_logprobs(self, ids: np.ndarray) -> np.ndarray:
        """log P(w_i | history) for positions 1..len-1 (position 0 is <s>)."""
        L = len(ids)
        if L < 2:
            return np.zeros(0)
        probs = np.full(L - 1, self.lambdas[-1] / self.V)
        lam = self.lambdas
        for n in range(1, self.order + 1):
            w = lam[self.order - n]
            if n == 1:
                c = self._lookup(self.keys[1], self.counts[1], ids[1:])
                probs += w * c / max(1, self.total)
                continue
            # n-gram ending at position i needs i >= n-1
            q = self._keys(ids, n)  # covers ending positions n-1..L-1
            num = self._lookup(self.keys[n], self.counts[n], q)
            # ctx for ngram starting at j is ids[j:j+n-1]
            ctxq = self._keys(ids, n - 1)[: len(q)]
            den = self._lookup(self.ctx_keys[n], self.ctx_counts[n], ctxq)
            p = np.where(den > 0, num / np.maximum(den, 1), 0.0)
            probs[n - 2:] += w * p
        return np.log(probs)

    def state(self):
        return dict(order=self.order, V=self.V, lambdas=self.lambdas, keys=self.keys, counts=self.counts,
                    ctx_keys=self.ctx_keys, ctx_counts=self.ctx_counts, total=self.total)

    @classmethod
    def from_state(cls, s):
        m = cls(s["order"], s["V"], s["lambdas"])
        m.keys, m.counts, m.ctx_keys, m.ctx_counts, m.total = s["keys"], s["counts"], s["ctx_keys"], s["ctx_counts"], s["total"]
        return m


def llr_features(lm_h: NGramLM, lm_a: NGramLM, ids: np.ndarray) -> np.ndarray:
    lh = lm_h.token_logprobs(ids)
    la = lm_a.token_logprobs(ids)
    if len(lh) == 0:
        return np.zeros(8)
    d = la - lh
    return np.array([
        d.mean(), d.std(), np.percentile(d, 10), np.percentile(d, 90), (d > 0).mean(),
        -lh.mean(), -la.mean(), lh.std(),
    ])


LLR_NAMES = ["llr_mean", "llr_std", "llr_p10", "llr_p90", "llr_pos_frac", "ppl_human_lm", "ppl_ai_lm", "lp_human_std"]
