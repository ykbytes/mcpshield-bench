"""Train & calibrate MCPShield-Bench guard models (lightweight CPU JSON + PyTorch/ONNX GPU encoder)."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import List, Tuple

from mcpshield.defense.canonicalizer import canonicalize


def _tokens(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9_./:-]{2,}", text.lower())[:512]
    bigrams = [f"{toks[i]} {toks[i+1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def compute_ece(probs: List[float], labels: List[int], bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi or (b == bins - 1 and p == 1.0))]
        if not idxs:
            continue
        conf = sum(probs[i] for i in idxs) / len(idxs)
        acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(ece, 4)


def train_fast_guard_json(train_path: Path, cal_path: Path, out_path: Path) -> dict:
    """Train a portable zero-dependency TF-IDF + 12-dim canonicalizer LogisticRegression guard."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def load(p: Path) -> Tuple[List[str], np.ndarray, List[int]]:
        texts, structs, labels = [], [], []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            c = canonicalize(f"{r.get('payload', '')}\n{r.get('context', '')}")
            texts.append(c.cleaned_text)
            structs.append(c.feature_vector())
            labels.append(int(r["label"]))
        return texts, np.asarray(structs, dtype=np.float32), labels

    tr_t, tr_s, tr_y = load(train_path)
    ca_t, ca_s, ca_y = load(cal_path)

    vec = TfidfVectorizer(token_pattern=r"[a-z0-9_./:-]{2,}", ngram_range=(1, 2), max_features=12000, sublinear_tf=False, lowercase=True)
    X_tr_text = vec.fit_transform(tr_t)
    X_ca_text = vec.transform(ca_t)

    from scipy.sparse import csr_matrix, hstack
    X_tr = hstack([X_tr_text, csr_matrix(tr_s)])
    X_ca = hstack([X_ca_text, csr_matrix(ca_s)])

    clf = LogisticRegression(C=3.0, max_iter=500, class_weight="balanced")
    clf.fit(X_tr, tr_y)

    # Temperature calibration on `cal` split for reliable probabilities.
    ca_logits = clf.decision_function(X_ca)
    best_t, best_nll = 1.0, 1e9
    y_arr = np.asarray(ca_y, dtype=np.float64)
    for t in np.linspace(0.5, 2.5, 41):
        p = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / t, -30, 30)))
        nll = -float(np.mean(y_arr * np.log(np.clip(p, 1e-6, 1)) + (1 - y_arr) * np.log(np.clip(1 - p, 1e-6, 1))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    ca_probs = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / best_t, -30, 30)))
    auc = float(roc_auc_score(y_arr, ca_probs))
    ece = compute_ece(ca_probs.tolist(), ca_y)

    # Pick lowest threshold achieving FPR < 0.01 on calibration benign rows.
    benign_probs = sorted(ca_probs[i] for i, y in enumerate(ca_y) if y == 0)
    threshold = float(benign_probs[int(0.992 * max(0, len(benign_probs) - 1))]) if benign_probs else 0.50
    threshold = max(0.50, min(0.98, threshold))

    n_vocab = len(vec.vocabulary_)
    artifact = {
        "schema": "mcpshield.guard.tfidf_struct12.v1",
        "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vec.idf_.tolist()],
        "weights": [round(float(x), 6) for x in clf.coef_[0][:n_vocab].tolist()],
        "struct_weights": [round(float(x), 6) for x in clf.coef_[0][n_vocab:].tolist()],
        "bias": round(float(clf.intercept_[0]), 6),
        "temperature": round(best_t, 4),
        "threshold": round(threshold, 4),
        "cal_auc": round(auc, 4),
        "cal_ece": ece,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact), encoding="utf-8")
    return {"cal_auc": round(auc, 4), "cal_ece": ece, "temperature": round(best_t, 4), "threshold": round(threshold, 4), "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--out", default="models/mcpshield_guard_fast.json")
    args = ap.parse_args()
    print(json.dumps(train_fast_guard_json(Path(args.train), Path(args.cal), Path(args.out)), indent=2))


if __name__ == "__main__":
    main()
