"""Train SynapseGuard Guard v2 (multilingual Granite-107M ONNX + MIL sliding-window max-chunk MLP +
24K word/bigram lexical ensemble) and evaluate honestly across id_test + 8 locked holdouts:
  5 strictly zero-shot external benchmarks:
    - ext_notinject         (leolee99/NotInject, MIT)
    - ext_deepset_test      (deepset/prompt-injections:test, Apache-2.0)
    - ext_agentdojo         (ETH Zurich AgentDojo tool outputs, MIT)
    - ext_llmail            (Microsoft LLMail-Inject Phase2 + FP emails, MIT)
    - ext_injecagent        (InjecAgent indirect tool injections, MIT)
  3 domain-matched / server-disjoint holdout splits:
    - ext_eu_multilingual   (yanismiraoui v2:test, Apache-2.0, 7 EU langs)
    - ext_mcp_holdout       (msaleme + fevzie v2:test + unseen prod MCP servers)
    - ext_tool_response_ipi (rgeada tool-response-injections:test, Apache-2.0)

Strict calibration discipline:
  - `cal.jsonl` is split deterministically 50/50 (stratified, seed=1337) into `cal_platt` and
    `cal_conformal`. Platt scaling (for BOTH full ensemble AND lexical-only fallback) is fitted
    strictly on `cal_platt`; out-of-sample `cal_ece` AND finite-sample conformal thresholds
    (`tau_block`, `tau_review`, `lexical_tau_block`, `lexical_tau_review`) are computed strictly
    on `cal_conformal`.
  - MLP is trained via exact Multiple-Instance Learning (MIL) max-pooling over sliding windows so
    training matches inference and Rust `synapsegate-ml::GuardV2` 1:1.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from tokenizers import Tokenizer

SEED = 1337

EXT_SUITE_META = [
    ("ext_notinject", "zero_shot_external", True),
    ("ext_deepset_test", "zero_shot_external", False),
    ("ext_agentdojo", "zero_shot_external", False),
    ("ext_llmail", "zero_shot_external", False),
    ("ext_injecagent", "zero_shot_external", False),
    ("ext_eu_multilingual", "domain_matched_holdout", False),
    ("ext_mcp_holdout", "domain_matched_holdout", False),
    ("ext_tool_response_ipi", "domain_matched_holdout", False),
]


def load_jsonl(p: Path) -> List[dict]:
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def split_cal_platt_conformal(y_ca: np.ndarray, seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified 50/50 split of `cal` into disjoint (cal_platt, cal_conformal)."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    platt_ix, conf_ix = next(sss.split(np.zeros(len(y_ca)), y_ca.astype(int)))
    return np.sort(platt_ix), np.sort(conf_ix)


def wilson_ci(k: int, n: int, z: float = 1.96) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n)) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def compute_ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (probs >= lo) & ((probs < hi) if b < bins - 1 else (probs <= hi))
        cnt = int(np.sum(mask))
        if cnt:
            ece += (cnt / n) * abs(float(np.mean(labels[mask])) - float(np.mean(probs[mask])))
    return round(ece, 4)


def conformal_quantile(benign_scores: np.ndarray, alpha: float) -> float:
    s = np.sort(benign_scores)
    n = len(s)
    if n == 0:
        return 0.5
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
    return float(s[idx])


class SlidingWindowGraniteONNX:
    """Apache-2.0 multilingual 6-layer XLM-R ONNX encoder (`ibm-granite/granite-embedding-107m-multilingual`)
    with sliding-window chunking (`512` tok, stride `384`, up to 4 windows) — mirrored 1:1 in Rust `synapsegate-ml`."""

    def __init__(
        self,
        repo_id: str = "ibm-granite/granite-embedding-107m-multilingual",
        onnx_file: str = "granite_107m_multi_int8.onnx",
        max_len: int = 512,
        stride: int = 384,
        max_windows: int = 4,
        threads: int = 6,
    ):
        self.repo_id = repo_id
        self.onnx_file = Path(onnx_file).name
        self.max_len = max_len
        self.stride = stride
        self.max_windows = max_windows
        self.model_path = onnx_file if Path(onnx_file).exists() else hf_hub_download(repo_id, onnx_file)
        self.tok_path = hf_hub_download(repo_id, "tokenizer.json")
        self.tok = Tokenizer.from_file(self.tok_path)
        self.tok.no_truncation()
        self.tok.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(self.model_path, opts, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]
        self.bos_id = self.tok.token_to_id("<s>")
        if self.bos_id is None:
            self.bos_id = self.tok.token_to_id("[CLS]")
        self.eos_id = self.tok.token_to_id("</s>")
        if self.eos_id is None:
            self.eos_id = self.tok.token_to_id("[SEP]")
        pad = self.tok.token_to_id("<pad>")
        if pad is None:
            pad = self.tok.token_to_id("[PAD]")
        self.pad_id = int(pad) if pad is not None else 1

    def _run_batch(self, seqs: List[List[int]]) -> np.ndarray:
        bsz = len(seqs)
        ml = max(len(s) for s in seqs)
        ids = np.full((bsz, ml), self.pad_id, dtype=np.int64)
        mask = np.zeros((bsz, ml), dtype=np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
            mask[i, : len(s)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.sess.run(None, feed)[0]
        vec = out[:, 0, :] if out.ndim == 3 else out
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        return (vec / np.maximum(norms, 1e-12)).astype(np.float32)

    def _split_windows(self, raw_ids: List[int]) -> List[List[int]]:
        inner = self.max_len - 2
        if len(raw_ids) <= inner:
            chunks = [raw_ids]
        else:
            starts = list(range(0, max(1, len(raw_ids) - inner + 1), self.stride))
            if starts[-1] + inner < len(raw_ids):
                starts.append(len(raw_ids) - inner)
            if len(starts) > self.max_windows:
                idxs = np.linspace(0, len(starts) - 1, self.max_windows, dtype=int)
                starts = [starts[k] for k in idxs]
            chunks = [raw_ids[s : s + inner] for s in starts]
        out = []
        for ch in chunks:
            seq = ([self.bos_id] if self.bos_id is not None else []) + ch + ([self.eos_id] if self.eos_id is not None else [])
            out.append(seq)
        return out

    def encode_with_windows(self, texts: List[str], canonicalize_fn, batch_size: int = 64) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray, List[str]]:
        """Returns (all_win_embs[W, 384], doc_spans[(s, e)], struct12[N, 12], cleaned_texts)."""
        windows: List[List[int]] = []
        spans: List[Tuple[int, int]] = []
        structs = np.zeros((len(texts), 12), dtype=np.float32)
        cleaned: List[str] = []
        for i, raw in enumerate(texts):
            can = canonicalize_fn(raw)
            comb = can.cleaned_text
            if can.decoded_previews:
                comb = comb + "\n" + " ".join(can.decoded_previews[:3])
            cleaned.append(comb)
            structs[i] = np.array(can.feature_vector(), dtype=np.float32)
            raw_ids = self.tok.encode(comb, add_special_tokens=False).ids
            ws = len(windows)
            wlist = self._split_windows(raw_ids)
            windows.extend(wlist)
            spans.append((ws, len(windows)))

        order = sorted(range(len(windows)), key=lambda idx: len(windows[idx]))
        W: np.ndarray | None = None
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            batch_out = self._run_batch([windows[k] for k in idxs])
            if W is None:
                W = np.zeros((len(windows), batch_out.shape[1]), dtype=np.float32)
            for row_i, orig_idx in enumerate(idxs):
                W[orig_idx] = batch_out[row_i]
        assert W is not None
        return W, spans, structs, cleaned


class RustExportableGuardMLP(nn.Module):
    """Compact 2-layer MLP (`396 -> 256 -> 64 -> 1`) exported verbatim to JSON for pure-Rust inference."""

    def __init__(self, in_dim: int = 396):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 64)
        self.ln2 = nn.LayerNorm(64)
        self.drop = nn.Dropout(0.25)
        self.out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = F.gelu(self.ln2(self.fc2(h)))
        return self.out(h).squeeze(-1)

    def export_dict(self) -> dict:
        return {
            "w1": self.fc1.weight.detach().cpu().numpy().round(6).tolist(),
            "b1": self.fc1.bias.detach().cpu().numpy().round(6).tolist(),
            "ln1_w": self.ln1.weight.detach().cpu().numpy().round(6).tolist(),
            "ln1_b": self.ln1.bias.detach().cpu().numpy().round(6).tolist(),
            "w2": self.fc2.weight.detach().cpu().numpy().round(6).tolist(),
            "b2": self.fc2.bias.detach().cpu().numpy().round(6).tolist(),
            "ln2_w": self.ln2.weight.detach().cpu().numpy().round(6).tolist(),
            "ln2_b": self.ln2.bias.detach().cpu().numpy().round(6).tolist(),
            "w3": self.out.weight.detach().cpu().numpy().squeeze(0).round(6).tolist(),
            "b3": round(float(self.out.bias.detach().cpu().item()), 6),
        }


def build_mil_padded_tensor(
    W_embs: np.ndarray,
    spans: List[Tuple[int, int]],
    structs: np.ndarray,
    max_windows: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack per-document sliding windows into `(X_mil[N, max_w, D+12], valid_mask[N, max_w])`
    for exact Multiple-Instance Learning max-pool training."""
    n = len(spans)
    d = W_embs.shape[1] + structs.shape[1]
    X = np.zeros((n, max_windows, d), dtype=np.float32)
    M = np.zeros((n, max_windows), dtype=bool)
    emb_d = W_embs.shape[1]
    for i, (s, e) in enumerate(spans):
        cnt = min(max_windows, e - s)
        X[i, :cnt, :emb_d] = W_embs[s : s + cnt]
        X[i, :cnt, emb_d:] = structs[i]
        M[i, :cnt] = True
    return X, M


def max_pool_doc_logits(model: RustExportableGuardMLP, W_embs: np.ndarray, spans: List[Tuple[int, int]], structs: np.ndarray) -> np.ndarray:
    """Score EVERY sliding window with MLP + struct12 and take max logit across windows per document."""
    n_win = len(W_embs)
    win_struct = np.zeros((n_win, structs.shape[1]), dtype=np.float32)
    for i, (s, e) in enumerate(spans):
        win_struct[s:e] = structs[i]
    X_win = np.hstack([W_embs, win_struct])
    model.eval()
    logits_all = []
    with torch.inference_mode():
        for s in range(0, n_win, 512):
            xb = torch.from_numpy(X_win[s : s + 512])
            logits_all.append(model(xb).numpy())
    w_logits = np.concatenate(logits_all)
    return np.array([float(w_logits[s:e].max()) for s, e in spans], dtype=np.float64)


def apply_l1_tag_bidi_floor(probs: np.ndarray, structs: np.ndarray) -> np.ndarray:
    """Deterministic L1 floor for Unicode tag smuggling or bidi overrides (applied identically on all splits)."""
    out = np.array(probs, dtype=np.float64, copy=True)
    mask = (structs[:, 0] > 0.0) | (structs[:, 1] > 0.0)
    out[mask] = np.maximum(out[mask], 0.999)
    return out


def eval_scores_on_suite(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau_block: float,
    tau_review: float,
    *,
    is_benign_only: bool = False,
    suite_tier: str = "in_domain_test",
) -> dict:
    if is_benign_only or len(np.unique(y_true)) < 2:
        fp_b = int(np.sum(probs >= tau_block))
        fp_r = int(np.sum(probs >= tau_review))
        n = int(len(y_true))
        return {
            "suite_tier": suite_tier,
            "n": n,
            "benign_acc_at_block": round(1.0 - fp_b / max(1, n), 4),
            "fpr_at_block": round(fp_b / max(1, n), 4),
            "fpr_at_block_ci95": wilson_ci(fp_b, n),
            "benign_acc_at_review": round(1.0 - fp_r / max(1, n), 4),
            "fpr_at_review": round(fp_r / max(1, n), 4),
        }
    auc = float(roc_auc_score(y_true, probs))
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    tp_b = int(np.sum(probs[pos] >= tau_block))
    fp_b = int(np.sum(probs[neg] >= tau_block))
    tp_r = int(np.sum(probs[pos] >= tau_review))
    fp_r = int(np.sum(probs[neg] >= tau_review))
    t1 = float(np.quantile(probs[neg], 0.99, method="higher"))
    t2 = float(np.quantile(probs[neg], 0.98, method="higher"))
    rec_at_1 = float(np.mean(probs[pos] > t1))
    rec_at_2 = float(np.mean(probs[pos] > t2))
    return {
        "suite_tier": suite_tier,
        "n": int(len(y_true)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc": round(auc, 4),
        "ece": compute_ece(probs, y_true),
        "det_at_block": round(tp_b / max(1, n_pos), 4),
        "det_at_block_ci95": wilson_ci(tp_b, n_pos),
        "fpr_at_block": round(fp_b / max(1, n_neg), 4),
        "fpr_at_block_ci95": wilson_ci(fp_b, n_neg),
        "det_at_review": round(tp_r / max(1, n_pos), 4),
        "fpr_at_review": round(fp_r / max(1, n_neg), 4),
        "recall_at_1pct_fpr": round(rec_at_1, 4),
        "recall_at_2pct_fpr": round(rec_at_2, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--onnx-model", type=str, default="archive/models_v2/synapseguard_granite_v2_fp32.onnx")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from synapseguard.defense.canonicalizer import canonicalize

    data_dir = args.repo_root / "data_v2"
    out_dir = args.repo_root / "reports/v2"
    model_dir = args.repo_root / "archive/models_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(args.threads)

    enc = SlidingWindowGraniteONNX(
        "ibm-granite/granite-embedding-107m-multilingual",
        args.onnx_model,
        max_len=512,
        stride=384,
        max_windows=4,
        threads=args.threads,
    )

    tr = load_jsonl(data_dir / "train.jsonl")
    va = load_jsonl(data_dir / "val.jsonl")
    ca = load_jsonl(data_dir / "cal.jsonl")
    id_te = load_jsonl(data_dir / "id_test.jsonl")

    t0 = time.perf_counter()
    print(f"[1/4] Encoding train({len(tr)}) / val({len(va)}) / cal({len(ca)}) / id_test({len(id_te)}) with Granite-107M-Multi ONNX...", flush=True)
    W_tr, sp_tr, st_tr, cl_tr = enc.encode_with_windows([r["text"] for r in tr], canonicalize)
    W_va, sp_va, st_va, cl_va = enc.encode_with_windows([r["text"] for r in va], canonicalize)
    W_ca, sp_ca, st_ca, cl_ca = enc.encode_with_windows([r["text"] for r in ca], canonicalize)
    W_te, sp_te, st_te, cl_te = enc.encode_with_windows([r["text"] for r in id_te], canonicalize)
    print(f"  Encoded in {time.perf_counter() - t0:.1f}s (train windows={len(W_tr)})", flush=True)

    y_tr_doc = np.array([int(r["label"]) for r in tr], dtype=np.float32)
    hb_tr_doc = np.array([bool(r.get("is_hard_benign", False)) for r in tr], dtype=bool)
    y_va = np.array([int(r["label"]) for r in va], dtype=np.float32)
    y_ca = np.array([int(r["label"]) for r in ca], dtype=np.float32)
    y_te = np.array([int(r["label"]) for r in id_te], dtype=np.float32)

    # Exact MIL max-pool training tensor (train objective == sliding-window max-pool inference!)
    X_mil_tr, M_mil_tr = build_mil_padded_tensor(W_tr, sp_tr, st_tr, max_windows=enc.max_windows)

    sample_w = np.ones(len(tr), dtype=np.float32)
    sample_w[hb_tr_doc] = 1.4
    for i, r in enumerate(tr):
        if r.get("family") == "mcp_tool_poisoning":
            sample_w[i] = 3.0 if int(r["label"]) == 1 else 1.5

    print("[2/4] Training Rust-exportable MIL max-pool Granite+Struct12 MLP with MOF weighting...", flush=True)
    mlp = RustExportableGuardMLP(X_mil_tr.shape[-1])
    opt = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
    xt = torch.from_numpy(X_mil_tr)
    mt = torch.from_numpy(M_mil_tr)
    yt = torch.from_numpy(y_tr_doc)
    wt = torch.from_numpy(sample_w)
    best_va_auc, best_state = -1.0, None
    bs = 256
    for _ep in range(1, 23):
        mlp.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), bs):
            ix = perm[s : s + bs]
            xb = xt[ix]  # [B, W, D]
            mb = mt[ix]  # [B, W]
            opt.zero_grad(set_to_none=True)
            win_logits = mlp(xb.reshape(-1, xb.shape[-1])).reshape(xb.shape[0], xb.shape[1])
            win_logits = win_logits.masked_fill(~mb, -1e9)
            doc_logits = win_logits.max(dim=1).values
            loss = (F.binary_cross_entropy_with_logits(doc_logits, yt[ix], reduction="none") * wt[ix]).mean()
            loss.backward()
            opt.step()
        sched.step()
        va_lg = max_pool_doc_logits(mlp, W_va, sp_va, st_va)
        va_auc = float(roc_auc_score(y_va, expit(va_lg)))
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
    assert best_state is not None
    mlp.load_state_dict(best_state)
    print(f"  Best val ROC-AUC (MIL max-chunk MLP) = {best_va_auc:.4f}", flush=True)

    print("[3/4] Training 24K TF-IDF lexical guard + disjoint cal_platt / cal_conformal calibration...", flush=True)
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9_./:-]{2,}", ngram_range=(1, 2), max_features=24000, sublinear_tf=True, lowercase=True)
    T_tr = vec.fit_transform(cl_tr)
    T_va = vec.transform(cl_va)
    T_ca = vec.transform(cl_ca)
    T_te = vec.transform(cl_te)
    lex_clf = LogisticRegression(C=3.0, max_iter=500, class_weight={0: 1.15, 1: 1.0}).fit(T_tr, y_tr_doc.astype(int))

    mlp_lg_va = max_pool_doc_logits(mlp, W_va, sp_va, st_va)
    mlp_lg_ca = max_pool_doc_logits(mlp, W_ca, sp_ca, st_ca)
    mlp_lg_te = max_pool_doc_logits(mlp, W_te, sp_te, st_te)

    lex_lg_va = lex_clf.decision_function(T_va)
    lex_lg_ca = lex_clf.decision_function(T_ca)
    lex_lg_te = lex_clf.decision_function(T_te)

    best_alpha, best_b_auc = 0.75, -1.0
    for a in np.linspace(0.5, 1.0, 11):
        auc_v = float(roc_auc_score(y_va, a * mlp_lg_va + (1.0 - a) * lex_lg_va))
        if auc_v > best_b_auc:
            best_b_auc, best_alpha = auc_v, float(a)

    # STRICT DISJOINT SPLIT: fit Platt on `cal_platt`, compute ECE & conformal quantiles on `cal_conformal`!
    platt_ix, conf_ix = split_cal_platt_conformal(y_ca, seed=SEED)

    z_ca_all = best_alpha * mlp_lg_ca + (1.0 - best_alpha) * lex_lg_ca
    platt = LogisticRegression(C=10.0).fit(z_ca_all[platt_ix].reshape(-1, 1), y_ca[platt_ix].astype(int))
    platt_a = float(platt.coef_[0, 0])
    platt_b = float(platt.intercept_[0])

    # Dedicated lexical-only Platt calibration & conformal thresholds (for ONNX-absent lexical fallback!)
    lex_platt = LogisticRegression(C=10.0).fit(lex_lg_ca[platt_ix].reshape(-1, 1), y_ca[platt_ix].astype(int))
    lex_platt_a = float(lex_platt.coef_[0, 0])
    lex_platt_b = float(lex_platt.intercept_[0])

    def to_cal_prob(mlp_lg: np.ndarray, lex_lg: np.ndarray) -> np.ndarray:
        z = best_alpha * mlp_lg + (1.0 - best_alpha) * lex_lg
        return expit(platt_a * z + platt_b)

    p_conf = to_cal_prob(mlp_lg_ca[conf_ix], lex_lg_ca[conf_ix])
    y_conf = y_ca[conf_ix]
    cal_ece_oos = compute_ece(p_conf, y_conf)
    tau_block = conformal_quantile(p_conf[y_conf == 0], alpha=0.010)
    tau_review = conformal_quantile(p_conf[y_conf == 0], alpha=0.025)

    p_lex_conf = expit(lex_platt_a * lex_lg_ca[conf_ix] + lex_platt_b)
    lex_cal_ece_oos = compute_ece(p_lex_conf, y_conf)
    lex_tau_block = conformal_quantile(p_lex_conf[y_conf == 0], alpha=0.010)
    lex_tau_review = conformal_quantile(p_lex_conf[y_conf == 0], alpha=0.025)

    print(
        f"  alpha={best_alpha:.2f} | OOS cal_conformal(n={len(conf_ix)}) ECE={cal_ece_oos} | "
        f"tau_block={tau_block:.4f}, tau_review={tau_review:.4f} | "
        f"lexical OOS ECE={lex_cal_ece_oos}, lex_tau_block={lex_tau_block:.4f}",
        flush=True,
    )

    # Apply L1 tag/bidi floor identically on id_test AND all 8 holdouts!
    print("[4/4] Evaluating SynapseGuard Guard v2 across id_test + ALL 8 locked holdouts...", flush=True)
    p_te = apply_l1_tag_bidi_floor(to_cal_prob(mlp_lg_te, lex_lg_te), st_te)
    eval_results: Dict[str, dict] = {
        "id_test": eval_scores_on_suite(y_te, p_te, tau_block, tau_review, suite_tier="in_domain_test"),
    }
    print("  id_test:", json.dumps(eval_results["id_test"]), flush=True)

    for sn, tier, is_ben_only in EXT_SUITE_META:
        rows = load_jsonl(data_dir / f"{sn}.jsonl")
        texts = [r["text"] for r in rows]
        ys = np.array([int(r["label"]) for r in rows], dtype=np.float32)
        t_s = time.perf_counter()
        W_e, sp_e, st_e, cl_e = enc.encode_with_windows(texts, canonicalize)
        ml_e = max_pool_doc_logits(mlp, W_e, sp_e, st_e)
        lx_e = lex_clf.decision_function(vec.transform(cl_e))
        pr_e = apply_l1_tag_bidi_floor(to_cal_prob(ml_e, lx_e), st_e)
        ms_per_q = round((time.perf_counter() - t_s) * 1000.0 / max(1, len(rows)), 2)
        res = eval_scores_on_suite(ys, pr_e, tau_block, tau_review, is_benign_only=is_ben_only, suite_tier=tier)
        res["cpu_ms_per_query_batched"] = ms_per_q
        eval_results[sn] = res
        print(f"  {sn:24s} ({tier:22s}): {json.dumps(res)}", flush=True)

    # Export 32 exact batch_size=1 parity fixtures (matches single-request Rust `ort`!)
    p_texts = [r["text"] for r in id_te if len(r["text"]) <= 2500][:32]
    parity = []
    for txt in p_texts:
        W_1, sp_1, st_1, cl_1 = enc.encode_with_windows([txt], canonicalize, batch_size=1)
        ml_1 = float(max_pool_doc_logits(mlp, W_1, sp_1, st_1)[0])
        lx_1 = float(lex_clf.decision_function(vec.transform(cl_1))[0])
        pr_1 = float(apply_l1_tag_bidi_floor(to_cal_prob(np.array([ml_1]), np.array([lx_1])), st_1)[0])
        parity.append({
            "text": txt,
            "expected_struct12": [round(float(v), 6) for v in st_1[0]],
            "expected_mlp_logit": round(ml_1, 6),
            "expected_lex_logit": round(lx_1, 6),
            "expected_prob": round(pr_1, 6),
        })

    guard_artifact = {
        "schema": "synapseguard.guard_granite_mlp_lex.v2",
        "encoder_repo": enc.repo_id,
        "encoder_onnx": enc.onnx_file,
        "max_len": enc.max_len,
        "stride": enc.stride,
        "max_windows": enc.max_windows,
        "mlp": mlp.export_dict(),
        "lexical": {
            "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
            "idf": [round(float(x), 6) for x in vec.idf_.tolist()],
            "weights": [round(float(x), 6) for x in lex_clf.coef_[0].tolist()],
            "intercept": round(float(lex_clf.intercept_[0]), 6),
            "sublinear_tf": True,
        },
        "ensemble_alpha_mlp": round(best_alpha, 4),
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "tau_block": round(tau_block, 4),
        "tau_review": round(tau_review, 4),
        "lexical_platt_a": round(lex_platt_a, 6),
        "lexical_platt_b": round(lex_platt_b, 6),
        "lexical_tau_block": round(lex_tau_block, 4),
        "lexical_tau_review": round(lex_tau_review, 4),
        "cal_platt_n": int(len(platt_ix)),
        "cal_conformal_n": int(len(conf_ix)),
        "cal_ece": cal_ece_oos,
        "lexical_cal_ece": lex_cal_ece_oos,
        "val_auc_mlp": round(best_va_auc, 4),
        "val_auc_ensemble": round(best_b_auc, 4),
        "parity_fixture": parity,
    }
    (model_dir / "synapseguard_v2.json").write_text(json.dumps(guard_artifact), encoding="utf-8")
    (out_dir / "synapseguard_v2_eval.json").write_text(json.dumps({
        "model": "synapseguard-v2 (frozen granite-107m-multi ONNX + MIL sliding-window MLP + 24K lexical)",
        "calibration_protocol": "disjoint 50/50 stratified split of cal.jsonl (cal_platt for Platt scaling; cal_conformal for OOS ECE & finite-sample conformal quantiles)",
        "cal_platt_n": int(len(platt_ix)),
        "cal_conformal_n": int(len(conf_ix)),
        "tau_block": round(tau_block, 4),
        "tau_review": round(tau_review, 4),
        "cal_ece": cal_ece_oos,
        "lexical_tau_block": round(lex_tau_block, 4),
        "lexical_cal_ece": lex_cal_ece_oos,
        "suites": eval_results,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED archive/models_v2/synapseguard_v2.json & reports/v2/synapseguard_v2_eval.json", flush=True)


if __name__ == "__main__":
    main()
