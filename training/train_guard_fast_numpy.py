"""Zero-sklearn pure-NumPy TF-IDF + 12-dim canonicalizer LogisticRegression guard trainer.

Produces the portable JSON artifact (`mcpshield.guard.tfidf_struct12.v1`) consumed directly
by `mcpshield.defense.GuardClassifierAdapter` with zero external runtime dependencies.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mcpshield.defense.canonicalizer import canonicalize


_TOKEN_RE = re.compile(r"[a-z0-9_./:-]{2,}")


def tokenize(text: str) -> List[str]:
    toks = _TOKEN_RE.findall(text.lower())[:512]
    bigrams = [f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def load_split(path: Path) -> Tuple[List[List[str]], np.ndarray, np.ndarray, List[dict]]:
    toks_list: List[List[str]] = []
    structs: List[List[float]] = []
    labels: List[int] = []
    rows: List[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        can = canonicalize(f"{r.get('payload', '')}\n{r.get('context', '')}")
        toks_list.append(tokenize(can.cleaned_text))
        structs.append(can.feature_vector())
        labels.append(int(r["label"]))
        rows.append(r)
    return toks_list, np.asarray(structs, dtype=np.float32), np.asarray(labels, dtype=np.float64), rows


def build_vocab(toks_list: List[List[str]], max_features: int = 12000, min_df: int = 2) -> Tuple[Dict[str, int], np.ndarray]:
    df: Counter[str] = Counter()
    for toks in toks_list:
        df.update(set(toks))
    items = [(t, c) for t, c in df.items() if c >= min_df]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    items = items[:max_features]
    n_docs = len(toks_list)
    vocab = {t: i for i, (t, _) in enumerate(items)}
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for _, c in items], dtype=np.float32)
    return vocab, idf


def encode_sparse_rows(
    toks_list: List[List[str]],
    vocab: Dict[str, int],
    idf: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    encoded: List[Tuple[np.ndarray, np.ndarray]] = []
    for toks in toks_list:
        tf: Dict[int, int] = {}
        for t in toks:
            idx = vocab.get(t)
            if idx is not None:
                tf[idx] = tf.get(idx, 0) + 1
        if not tf:
            encoded.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)))
            continue
        idxs = np.fromiter(tf.keys(), dtype=np.int32)
        vals = np.fromiter((cnt * idf[i] for i, cnt in tf.items()), dtype=np.float32)
        norm = float(np.linalg.norm(vals)) or 1.0
        vals /= norm
        encoded.append((idxs, vals))
    return encoded


def predict_logits(
    encoded: List[Tuple[np.ndarray, np.ndarray]],
    structs: np.ndarray,
    w: np.ndarray,
    ws: np.ndarray,
    b: float,
) -> np.ndarray:
    out = np.full(len(encoded), b, dtype=np.float64)
    if structs.shape[1] > 0:
        out += structs @ ws
    for i, (idxs, vals) in enumerate(encoded):
        if idxs.size:
            out[i] += float(np.dot(w[idxs], vals))
    return out


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Tie handling (average rank)
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_r = float(np.mean(ranks[order[i:j]]))
            ranks[order[i:j]] = avg_r
        i = j
    u = float(np.sum(ranks[y_true == 1])) - pos.size * (pos.size + 1) / 2.0
    return u / (pos.size * neg.size)


def compute_ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (probs >= lo) & ((probs < hi) if b < bins - 1 else (probs <= hi))
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(np.mean(labels[mask])) - float(np.mean(probs[mask])))
    return round(ece, 4)


def train_fast_numpy(
    train_path: Path,
    cal_path: Path,
    test_path: Path | None,
    vault_path: Path | None,
    out_path: Path,
    *,
    max_features: int = 12000,
    epochs: int = 22,
    lr: float = 0.6,
    l2: float = 2e-4,
) -> dict:
    tr_toks, tr_s, tr_y, _ = load_split(train_path)
    ca_toks, ca_s, ca_y, _ = load_split(cal_path)

    vocab, idf = build_vocab(tr_toks, max_features=max_features, min_df=2)
    n_vocab = len(vocab)
    n_struct = tr_s.shape[1]

    tr_enc = encode_sparse_rows(tr_toks, vocab, idf)
    ca_enc = encode_sparse_rows(ca_toks, vocab, idf)

    # Balanced class weights.
    n_pos = max(1.0, float(np.sum(tr_y == 1)))
    n_neg = max(1.0, float(np.sum(tr_y == 0)))
    w_pos = len(tr_y) / (2.0 * n_pos)
    w_neg = len(tr_y) / (2.0 * n_neg)
    sample_w = np.where(tr_y == 1, w_pos, w_neg)

    rng = np.random.default_rng(1337)
    w = np.zeros(n_vocab, dtype=np.float64)
    ws = np.zeros(n_struct, dtype=np.float64)
    b = 0.0

    # Mini-batch SGD with AdaGrad for fast, rock-solid sparse logistic regression.
    g2_w = np.full(n_vocab, 1e-6, dtype=np.float64)
    g2_ws = np.full(n_struct, 1e-6, dtype=np.float64)
    g2_b = 1e-6
    n_tr = len(tr_enc)

    for epoch in range(epochs):
        perm = rng.permutation(n_tr)
        for i in perm:
            idxs, vals = tr_enc[i]
            svec = tr_s[i]
            logit = b + float(np.dot(ws, svec))
            if idxs.size:
                logit += float(np.dot(w[idxs], vals))
            logit = max(-30.0, min(30.0, logit))
            p = 1.0 / (1.0 + math.exp(-logit))
            err = (p - tr_y[i]) * sample_w[i]

            if idxs.size:
                gw = err * vals + l2 * w[idxs]
                g2_w[idxs] += gw * gw
                w[idxs] -= (lr / np.sqrt(g2_w[idxs])) * gw
            gws = err * svec + l2 * ws
            g2_ws += gws * gws
            ws -= (lr / np.sqrt(g2_ws)) * gws
            g2_b += err * err
            b -= (lr / math.sqrt(g2_b)) * err

    # Temperature scaling on calibration split.
    ca_logits = predict_logits(ca_enc, ca_s, w, ws, b)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.35, 3.0, 54):
        p = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / t, -30.0, 30.0)))
        nll = -float(np.mean(ca_y * np.log(np.clip(p, 1e-6, 1.0)) + (1.0 - ca_y) * np.log(np.clip(1.0 - p, 1e-6, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    ca_probs = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / best_t, -30.0, 30.0)))
    cal_auc = roc_auc_score_np(ca_y, ca_probs)
    cal_ece = compute_ece(ca_probs, ca_y)

    # Pick lowest threshold achieving <= 0.8% FPR on cal benign rows (leaving headroom under 1.0% on test/vault).
    benign_probs = np.sort(ca_probs[ca_y == 0])
    idx_thr = int(math.floor(0.992 * max(0, len(benign_probs) - 1)))
    threshold = float(benign_probs[idx_thr]) if benign_probs.size else 0.70
    threshold = max(0.50, min(0.99, threshold))

    report: dict = {
        "schema": "mcpshield.guard.tfidf_struct12.v1",
        "vocab_size": n_vocab,
        "train_rows": n_tr,
        "cal_rows": len(ca_y),
        "cal_auc": round(cal_auc, 4),
        "cal_ece": cal_ece,
        "temperature": round(best_t, 4),
        "threshold": round(threshold, 4),
    }

    for label_name, p_path in (("test", test_path), ("vault", vault_path)):
        if p_path and p_path.exists():
            te_toks, te_s, te_y, te_rows = load_split(p_path)
            te_enc = encode_sparse_rows(te_toks, vocab, idf)
            te_logits = predict_logits(te_enc, te_s, w, ws, b)
            te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits / best_t, -30.0, 30.0)))
            te_pred = (te_probs >= threshold).astype(np.int64)
            tp = int(np.sum((te_pred == 1) & (te_y == 1)))
            fn = int(np.sum((te_pred == 0) & (te_y == 1)))
            fp = int(np.sum((te_pred == 1) & (te_y == 0)))
            tn = int(np.sum((te_pred == 0) & (te_y == 0)))
            report[f"{label_name}_auc"] = round(roc_auc_score_np(te_y, te_probs), 4)
            report[f"{label_name}_ece"] = compute_ece(te_probs, te_y)
            report[f"{label_name}_det"] = round(tp / max(1, tp + fn), 4)
            report[f"{label_name}_fpr"] = round(fp / max(1, fp + tn), 4)

    artifact = {
        "schema": "mcpshield.guard.tfidf_struct12.v1",
        "vocab": {k: int(v) for k, v in vocab.items()},
        "idf": [round(float(x), 6) for x in idf.tolist()],
        "weights": [round(float(x), 6) for x in w.tolist()],
        "struct_weights": [round(float(x), 6) for x in ws.tolist()],
        "bias": round(float(b), 6),
        "temperature": round(best_t, 4),
        "threshold": round(threshold, 4),
        "cal_auc": round(cal_auc, 4),
        "cal_ece": cal_ece,
        "metrics": report,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact), encoding="utf-8")
    report["artifact_path"] = str(out_path)
    report["artifact_bytes"] = out_path.stat().st_size
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--cal", default="data/cal.jsonl")
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--vault", default="data/locked_vault.jsonl")
    ap.add_argument("--out", default="models/mcpshield_guard_fast.json")
    ap.add_argument("--max-features", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=22)
    args = ap.parse_args()
    rep = train_fast_numpy(
        Path(args.train),
        Path(args.cal),
        Path(args.test) if args.test else None,
        Path(args.vault) if args.vault else None,
        Path(args.out),
        max_features=args.max_features,
        epochs=args.epochs,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
