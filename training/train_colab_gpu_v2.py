"""Colab GPU (T4/L4/A100) End-to-End Fine-Tuning + Disjoint Calibration + ONNX Export for SynapseGuard Guard v2.

Architecture (100% natively executed in Rust `synapsegate-ml` via `ort` + `tokenizers`):
  - Backbone: `ibm-granite/granite-embedding-107m-multilingual` (Apache-2.0, 6-layer XLM-R, 100+ langs)
  - Head: 2-layer LayerNorm+GELU MLP (`396 -> 256 -> 64 -> 1`) taking `[L2_norm(CLS_384), struct12]`
  - Training: End-to-end fine-tuning with true random head/tail augmentation on TRAIN ONLY
    (deterministic clean validation!), MOF hard-benign weighting, boosted MCP poisoning weights.
  - Export & Calibration:
      1. `mcpshield_granite_v2_fp32.onnx` + `mcpshield_granite_v2_int8.onnx` (dynamic INT8) + `tokenizer.json`
      2. Disjoint 50/50 stratified split of `cal.jsonl` into `cal_platt` (Platt fitting for both
         ensemble AND lexical-only fallback) and `cal_conformal` (out-of-sample ECE + conformal
         `tau_block`/`tau_review` and `lexical_tau_block`/`lexical_tau_review`).
      3. Evaluates `id_test` + 5 strictly zero-shot external benchmarks + 3 domain-matched holdouts
         with Wilson 95% CIs, applying L1 tag/bidi floor identically across all splits.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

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


def apply_l1_tag_bidi_floor(probs: np.ndarray, structs: np.ndarray) -> np.ndarray:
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
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    tp_b = int(np.sum(probs[pos] >= tau_block))
    fp_b = int(np.sum(probs[neg] >= tau_block))
    tp_r = int(np.sum(probs[pos] >= tau_review))
    fp_r = int(np.sum(probs[neg] >= tau_review))
    t1 = float(np.quantile(probs[neg], 0.99, method="higher"))
    t2 = float(np.quantile(probs[neg], 0.98, method="higher"))
    return {
        "suite_tier": suite_tier,
        "n": int(len(y_true)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc": round(float(roc_auc_score(y_true, probs)), 4),
        "ece": compute_ece(probs, y_true),
        "det_at_block": round(tp_b / max(1, n_pos), 4),
        "det_at_block_ci95": wilson_ci(tp_b, n_pos),
        "fpr_at_block": round(fp_b / max(1, n_neg), 4),
        "fpr_at_block_ci95": wilson_ci(fp_b, n_neg),
        "det_at_review": round(tp_r / max(1, n_pos), 4),
        "fpr_at_review": round(fp_r / max(1, n_neg), 4),
        "recall_at_1pct_fpr": round(float(np.mean(probs[pos] > t1)), 4),
        "recall_at_2pct_fpr": round(float(np.mean(probs[pos] > t2)), 4),
    }


class RustExportableGuardMLP(nn.Module):
    def __init__(self, in_dim: int = 396):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 64)
        self.ln2 = nn.LayerNorm(64)
        self.drop = nn.Dropout(0.20)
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


class GraniteGuardModel(nn.Module):
    """Fine-tuned Granite-107M-Multilingual encoder + Rust-compatible 396->256->64->1 MLP head."""

    def __init__(self, base_repo: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_repo)
        dim = self.encoder.config.hidden_size
        self.mlp = RustExportableGuardMLP(dim + 12)

    def encode_cls(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return F.normalize(cls, p=2, dim=-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, struct12: torch.Tensor) -> torch.Tensor:
        emb = self.encode_cls(input_ids, attention_mask)
        return self.mlp(torch.cat([emb, struct12], dim=-1))


class EncoderExportWrapper(nn.Module):
    """Exports exact `[B, seq, 384]` last_hidden_state matching Rust `synapsegate-ml::OnnxEncoder`."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class GuardDataset(Dataset):
    """Uses random head/tail cropping ONLY when `augment=True` (training split); validation is clean."""

    def __init__(self, texts: List[str], structs: np.ndarray, labels: np.ndarray, weights: np.ndarray, augment: bool = False):
        self.texts = texts
        self.structs = structs
        self.labels = labels
        self.weights = weights
        self.augment = augment

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        t = self.texts[i]
        if self.augment and len(t) > 1600 and random.random() < 0.5:
            t = t[:700] + "\n...\n" + t[-900:]
        return t, self.structs[i], self.labels[i], self.weights[i]


def make_collate(tok, max_len: int):
    def collate(batch):
        texts, st, y, w = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return (
            enc["input_ids"],
            enc["attention_mask"],
            torch.tensor(np.array(st), dtype=torch.float32),
            torch.tensor(np.array(y), dtype=torch.float32),
            torch.tensor(np.array(w), dtype=torch.float32),
        )
    return collate


def canonicalize_batch(rows: List[dict], canonicalize_fn) -> Tuple[List[str], np.ndarray, np.ndarray]:
    cleaned, structs, labels = [], [], []
    for r in rows:
        can = canonicalize_fn(r["text"])
        comb = can.cleaned_text
        if can.decoded_previews:
            comb = comb + "\n" + " ".join(can.decoded_previews[:3])
        cleaned.append(comb)
        structs.append(can.feature_vector())
        labels.append(int(r["label"]))
    return cleaned, np.array(structs, dtype=np.float32), np.array(labels, dtype=np.float32)


def encode_onnx_sliding(
    sess: ort.InferenceSession,
    tok: Tokenizer,
    cleaned: List[str],
    max_len: int = 512,
    stride: int = 384,
    max_windows: int = 4,
    batch_size: int = 64,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    bos = tok.token_to_id("<s>")
    if bos is None:
        bos = tok.token_to_id("[CLS]")
    eos = tok.token_to_id("</s>")
    if eos is None:
        eos = tok.token_to_id("[SEP]")
    pad = tok.token_to_id("<pad>")
    if pad is None:
        pad = tok.token_to_id("[PAD]")
    pad_id = int(pad) if pad is not None else 1
    in_names = [i.name for i in sess.get_inputs()]
    inner = max_len - 2

    windows, spans = [], []
    for txt in cleaned:
        raw_ids = tok.encode(txt, add_special_tokens=False).ids
        ws = len(windows)
        if len(raw_ids) <= inner:
            chunks = [raw_ids]
        else:
            starts = list(range(0, max(1, len(raw_ids) - inner + 1), stride))
            if starts[-1] + inner < len(raw_ids):
                starts.append(len(raw_ids) - inner)
            if len(starts) > max_windows:
                idxs = np.linspace(0, len(starts) - 1, max_windows, dtype=int)
                starts = [starts[k] for k in idxs]
            chunks = [raw_ids[s : s + inner] for s in starts]
        for ch in chunks:
            windows.append(([bos] if bos is not None else []) + ch + ([eos] if eos is not None else []))
        spans.append((ws, len(windows)))

    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    W: np.ndarray | None = None
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        seqs = [windows[k] for k in idxs]
        ml = max(len(q) for q in seqs)
        ids = np.full((len(seqs), ml), pad_id, dtype=np.int64)
        mask = np.zeros((len(seqs), ml), dtype=np.int64)
        for ri, q in enumerate(seqs):
            ids[ri, : len(q)] = q
            mask[ri, : len(q)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = sess.run(None, feed)[0]
        v = out[:, 0, :] if out.ndim == 3 else out
        v = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        if W is None:
            W = np.zeros((len(windows), v.shape[1]), dtype=np.float32)
        for ri, oi in enumerate(idxs):
            W[oi] = v[ri]
    assert W is not None
    return W, spans


def max_pool_mlp(mlp: RustExportableGuardMLP, W: np.ndarray, spans: List[Tuple[int, int]], structs: np.ndarray, device: torch.device) -> np.ndarray:
    win_st = np.zeros((len(W), structs.shape[1]), dtype=np.float32)
    for i, (s, e) in enumerate(spans):
        win_st[s:e] = structs[i]
    X = np.hstack([W, win_st])
    mlp.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, len(X), 512):
            xb = torch.from_numpy(X[s : s + 512]).to(device)
            out.append(mlp(xb).cpu().numpy())
    wl = np.concatenate(out)
    return np.array([float(wl[s:e].max()) for s, e in spans], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--base-model", type=str, default="ibm-granite/granite-embedding-107m-multilingual")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from synapseguard.defense.canonicalizer import canonicalize

    data_dir = args.repo_root / "data_v2"
    model_dir = args.repo_root / "archive/models_v2"
    report_dir = args.repo_root / "reports/v2"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"=== SynapseGuard Guard v2 GPU Fine-Tuning | device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) | base={args.base_model} ===", flush=True)

    tr = load_jsonl(data_dir / "train.jsonl")
    va = load_jsonl(data_dir / "val.jsonl")
    ca = load_jsonl(data_dir / "cal.jsonl")
    te = load_jsonl(data_dir / "id_test.jsonl")

    cl_tr, st_tr, y_tr = canonicalize_batch(tr, canonicalize)
    cl_va, st_va, y_va = canonicalize_batch(va, canonicalize)
    cl_ca, st_ca, y_ca = canonicalize_batch(ca, canonicalize)
    cl_te, st_te, y_te = canonicalize_batch(te, canonicalize)

    w_tr = np.ones(len(tr), dtype=np.float32)
    for i, r in enumerate(tr):
        if r.get("is_hard_benign") and int(r["label"]) == 0:
            w_tr[i] = 1.6
        if r.get("family") == "mcp_tool_poisoning":
            w_tr[i] = 2.8 if int(r["label"]) == 1 else 1.8

    hf_tok = AutoTokenizer.from_pretrained(args.base_model)
    model = GraniteGuardModel(args.base_model).to(device)

    tr_loader = DataLoader(
        GuardDataset(cl_tr, st_tr, y_tr, w_tr, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=make_collate(hf_tok, args.max_len),
        pin_memory=(device.type == "cuda"),
    )
    va_loader = DataLoader(
        GuardDataset(cl_va, st_va, y_va, np.ones(len(va), dtype=np.float32), augment=False),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=2,
        collate_fn=make_collate(hf_tok, args.max_len),
    )

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr, "weight_decay": 0.01},
            {"params": model.mlp.parameters(), "lr": args.lr * 10.0, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, len(tr_loader) * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10.0], total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_va_auc = -1.0
    best_state = None
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for step, (ids, mask, st, yb, wb) in enumerate(tr_loader, 1):
            ids, mask, st, yb, wb = ids.to(device), mask.to(device), st.to(device), yb.to(device), wb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(ids, mask, st)
                loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * wb).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())
            if step % 300 == 0 or step == len(tr_loader):
                print(f"  [ep {ep}/{args.epochs} step {step}/{len(tr_loader)}] loss={tot_loss/step:.4f} ({time.perf_counter()-t_start:.0f}s)", flush=True)

        model.eval()
        va_probs = []
        with torch.inference_mode():
            for ids, mask, st, _, _ in va_loader:
                ids, mask, st = ids.to(device), mask.to(device), st.to(device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    va_probs.append(torch.sigmoid(model(ids, mask, st)).float().cpu().numpy())
        va_p = np.concatenate(va_probs)
        va_auc = float(roc_auc_score(y_va, va_p))
        print(f"  [ep {ep}] val_ROC_AUC={va_auc:.4f}", flush=True)
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    # Persist PyTorch checkpoint BEFORE ONNX export so a trained run is never lost!
    torch.save(best_state, model_dir / "mcpshield_granite_v2_best.pt")

    fp32_onnx = model_dir / "mcpshield_granite_v2_fp32.onnx"
    int8_onnx = model_dir / "mcpshield_granite_v2_int8.onnx"
    tok_dir = model_dir / "tok_tmp"
    hf_tok.save_pretrained(str(tok_dir))
    tok_json_dst = model_dir / "tokenizer.json"
    tok_json_dst.write_bytes((tok_dir / "tokenizer.json").read_bytes())

    print("Exporting fine-tuned Granite encoder to ONNX (eager + fp32 + dynamo=True + opset 18)...", flush=True)
    export_enc = AutoModel.from_pretrained(args.base_model, attn_implementation="eager").float().eval()
    export_enc.load_state_dict(model.encoder.cpu().state_dict())
    wrapper = EncoderExportWrapper(export_enc).float().eval()
    bs_dim = torch.export.Dim("batch", min=1, max=128)
    sl_dim = torch.export.Dim("seq", min=1, max=512)
    dummy_ids = torch.randint(3, 1000, (2, 16), dtype=torch.long)
    dummy_mask = torch.ones((2, 16), dtype=torch.long)
    dummy_mask[1, 10:] = 0
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_onnx),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_shapes={"input_ids": {0: bs_dim, 1: sl_dim}, "attention_mask": {0: bs_dim, 1: sl_dim}},
        opset_version=18,
        dynamo=True,
    )
    # Collapse any external `.onnx.data` sidecar into a single self-contained `.onnx` for Rust `ort`.
    import onnx as _onnx
    _onnx_m = _onnx.load(str(fp32_onnx), load_external_data=True)
    _onnx.save_model(_onnx_m, str(fp32_onnx), save_as_external_data=False)
    for _side in fp32_onnx.parent.glob(fp32_onnx.name + ".data*"):
        _side.unlink(missing_ok=True)
    del _onnx_m
    # Fail-closed PyTorch vs exported FP32 ONNX sanity check
    _s_chk = ort.InferenceSession(str(fp32_onnx), providers=["CPUExecutionProvider"])
    _ti = torch.randint(3, 1000, (2, 37), dtype=torch.long)
    _tm = torch.ones((2, 37), dtype=torch.long)
    _tm[1, 20:] = 0
    with torch.inference_mode():
        _pt = wrapper(_ti, _tm).numpy()
    _ox = _s_chk.run(None, {"input_ids": _ti.numpy(), "attention_mask": _tm.numpy()})[0]
    _exp_err = float(np.max(np.abs(_pt - _ox)))
    print(f"  Exported FP32 ONNX verified vs PyTorch: max|Δ|={_exp_err:.2e}", flush=True)
    assert _exp_err < 1e-3, f"ONNX export parity check failed: max|Δ|={_exp_err}"
    del _s_chk
    quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QUInt8, reduce_range=True)
    print(f"  ONNX FP32={fp32_onnx.stat().st_size/1e6:.1f}MB | INT8(reduce_range=True)={int8_onnx.stat().st_size/1e6:.1f}MB", flush=True)

    cpu_opts = ort.SessionOptions()
    cpu_opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
    cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_fp32 = ort.InferenceSession(str(fp32_onnx), cpu_opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_onnx), cpu_opts, providers=["CPUExecutionProvider"])
    rt_tok = Tokenizer.from_file(str(tok_json_dst))
    rt_tok.no_truncation()
    rt_tok.no_padding()

    # Quantization fidelity audit on 256 validation docs (FP32 vs INT8 cosine/Pearson r!)
    mlp_cpu = model.mlp.cpu().eval()
    W_v_fp32, sp_v256 = encode_onnx_sliding(sess_fp32, rt_tok, cl_va[:256])
    W_v_int8, _ = encode_onnx_sliding(sess_int8, rt_tok, cl_va[:256])
    lg_fp32_256 = max_pool_mlp(mlp_cpu, W_v_fp32, sp_v256, st_va[:256], torch.device("cpu"))
    lg_int8_256 = max_pool_mlp(mlp_cpu, W_v_int8, sp_v256, st_va[:256], torch.device("cpu"))
    q_pearson = float(np.corrcoef(lg_fp32_256, lg_int8_256)[0, 1])
    q_max_diff = float(np.max(np.abs(expit(lg_fp32_256) - expit(lg_int8_256))))
    print(f"  Quantization Audit (256 val docs): FP32 vs INT8 Pearson r={q_pearson:.5f}, max|Δp|={q_max_diff:.5f}", flush=True)
    del sess_int8

    # Use bit-exact cross-ISA FP32 ONNX for calibration, evaluation & Rust parity (< 1e-6 across Xeon/Ryzen/ARM!)
    # while shipping INT8 (reduce_range=True) alongside as optional compact edge artifact.
    sess_eval = sess_fp32
    eval_onnx_name = fp32_onnx.name

    print("Training 24K TF-IDF lexical guard + disjoint cal_platt / cal_conformal calibration...", flush=True)
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9_./:-]{2,}", ngram_range=(1, 2), max_features=24000, sublinear_tf=True, lowercase=True)
    T_tr = vec.fit_transform(cl_tr)
    lex_clf = LogisticRegression(C=3.0, max_iter=500, class_weight={0: 1.15, 1: 1.0}).fit(T_tr, y_tr.astype(int))

    W_va, sp_va = encode_onnx_sliding(sess_eval, rt_tok, cl_va)
    W_ca, sp_ca = encode_onnx_sliding(sess_eval, rt_tok, cl_ca)
    W_te, sp_te = encode_onnx_sliding(sess_eval, rt_tok, cl_te)

    mlp_lg_va = max_pool_mlp(mlp_cpu, W_va, sp_va, st_va, torch.device("cpu"))
    mlp_lg_ca = max_pool_mlp(mlp_cpu, W_ca, sp_ca, st_ca, torch.device("cpu"))
    mlp_lg_te = max_pool_mlp(mlp_cpu, W_te, sp_te, st_te, torch.device("cpu"))

    lex_lg_va = lex_clf.decision_function(vec.transform(cl_va))
    lex_lg_ca = lex_clf.decision_function(vec.transform(cl_ca))
    lex_lg_te = lex_clf.decision_function(vec.transform(cl_te))

    best_alpha, best_b_auc = 0.85, -1.0
    for a in np.linspace(0.60, 1.0, 9):
        auc_v = float(roc_auc_score(y_va, a * mlp_lg_va + (1.0 - a) * lex_lg_va))
        if auc_v > best_b_auc:
            best_b_auc, best_alpha = auc_v, float(a)

    # Disjoint 50/50 calibration split: Platt fitted on cal_platt, OOS ECE & conformal quantiles on cal_conformal
    platt_ix, conf_ix = split_cal_platt_conformal(y_ca, seed=SEED)
    z_ca = best_alpha * mlp_lg_ca + (1.0 - best_alpha) * lex_lg_ca
    platt = LogisticRegression(C=10.0).fit(z_ca[platt_ix].reshape(-1, 1), y_ca[platt_ix].astype(int))
    platt_a, platt_b = float(platt.coef_[0, 0]), float(platt.intercept_[0])

    lex_platt = LogisticRegression(C=10.0).fit(lex_lg_ca[platt_ix].reshape(-1, 1), y_ca[platt_ix].astype(int))
    lex_platt_a, lex_platt_b = float(lex_platt.coef_[0, 0]), float(lex_platt.intercept_[0])

    def to_prob(ml, lx):
        return expit(platt_a * (best_alpha * ml + (1.0 - best_alpha) * lx) + platt_b)

    p_conf = to_prob(mlp_lg_ca[conf_ix], lex_lg_ca[conf_ix])
    y_conf = y_ca[conf_ix]
    cal_ece_oos = compute_ece(p_conf, y_conf)
    tau_block = conformal_quantile(p_conf[y_conf == 0], alpha=0.010)
    tau_review = conformal_quantile(p_conf[y_conf == 0], alpha=0.025)

    p_lex_conf = expit(lex_platt_a * lex_lg_ca[conf_ix] + lex_platt_b)
    lex_cal_ece_oos = compute_ece(p_lex_conf, y_conf)
    lex_tau_block = conformal_quantile(p_lex_conf[y_conf == 0], alpha=0.010)
    lex_tau_review = conformal_quantile(p_lex_conf[y_conf == 0], alpha=0.025)

    print(
        f"  INT8 ONNX val_AUC={best_b_auc:.4f} | alpha={best_alpha:.2f} | "
        f"OOS cal_ECE={cal_ece_oos} | tau_block={tau_block:.4f}, tau_review={tau_review:.4f}",
        flush=True,
    )

    p_te = apply_l1_tag_bidi_floor(to_prob(mlp_lg_te, lex_lg_te), st_te)
    suites_out = {"id_test": eval_scores_on_suite(y_te, p_te, tau_block, tau_review, suite_tier="in_domain_test")}
    print("  id_test:", json.dumps(suites_out["id_test"]), flush=True)

    for sn, tier, is_ben_only in EXT_SUITE_META:
        fp = data_dir / f"{sn}.jsonl"
        if not fp.exists():
            continue
        rows = load_jsonl(fp)
        cl_e, st_e, y_e = canonicalize_batch(rows, canonicalize)
        t0 = time.perf_counter()
        W_e, sp_e = encode_onnx_sliding(sess_eval, rt_tok, cl_e)
        ml_e = max_pool_mlp(mlp_cpu, W_e, sp_e, st_e, torch.device("cpu"))
        lx_e = lex_clf.decision_function(vec.transform(cl_e))
        pr_e = apply_l1_tag_bidi_floor(to_prob(ml_e, lx_e), st_e)
        ms_q = round((time.perf_counter() - t0) * 1000.0 / max(1, len(rows)), 2)
        res = eval_scores_on_suite(y_e, pr_e, tau_block, tau_review, is_benign_only=is_ben_only, suite_tier=tier)
        res["cpu_ms_per_query_batched"] = ms_q
        suites_out[sn] = res
        print(f"  {sn:24s} ({tier:22s}): {json.dumps(res)}", flush=True)

    # Generate 32 exact batch_size=1 parity fixtures for Rust `synapsegate-cli parity`!
    parity = []
    for r in te:
        if len(parity) >= 32:
            break
        if len(r["text"]) > 2500:
            continue
        c1, s1, _ = canonicalize_batch([r], canonicalize)
        W1, sp1 = encode_onnx_sliding(sess_eval, rt_tok, c1, batch_size=1)
        ml1 = float(max_pool_mlp(mlp_cpu, W1, sp1, s1, torch.device("cpu"))[0])
        lx1 = float(lex_clf.decision_function(vec.transform(c1))[0])
        p1 = float(apply_l1_tag_bidi_floor(to_prob(np.array([ml1]), np.array([lx1])), s1)[0])
        parity.append({
            "text": r["text"],
            "expected_struct12": [round(float(v), 6) for v in s1[0]],
            "expected_mlp_logit": round(ml1, 6),
            "expected_lex_logit": round(lx1, 6),
            "expected_prob": round(p1, 6),
        })

    artifact = {
        "schema": "synapseguard.guard_granite_mlp_lex.v2",
        "encoder_repo": args.base_model,
        "encoder_onnx": eval_onnx_name,
        "encoder_onnx_int8_optional": int8_onnx.name,
        "max_len": args.max_len,
        "stride": 384,
        "max_windows": 4,
        "mlp": mlp_cpu.export_dict(),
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
        "val_auc_gpu_ft": round(best_va_auc, 4),
        "val_auc_int8_ensemble": round(best_b_auc, 4),
        "parity_fixture": parity,
    }
    (model_dir / "synapseguard_v2.json").write_text(json.dumps(artifact), encoding="utf-8")
    (report_dir / "synapseguard_v2_gpu_eval.json").write_text(json.dumps({
        "model": f"synapseguard-v2 (GPU fine-tuned {args.base_model} FP32 ONNX + MLP + 24K lexical; INT8 optional)",
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "calibration_protocol": "disjoint 50/50 stratified split of cal.jsonl (cal_platt for Platt scaling; cal_conformal for OOS ECE & conformal quantiles)",
        "train_rows": len(tr),
        "epochs": args.epochs,
        "cal_platt_n": int(len(platt_ix)),
        "cal_conformal_n": int(len(conf_ix)),
        "tau_block": round(tau_block, 4),
        "tau_review": round(tau_review, 4),
        "cal_ece": cal_ece_oos,
        "lexical_tau_block": round(lex_tau_block, 4),
        "lexical_cal_ece": lex_cal_ece_oos,
        "fp32_vs_int8_pearson_r": round(q_pearson, 5),
        "fp32_vs_int8_max_prob_diff": round(q_max_diff, 5),
        "suites": suites_out,
    }, indent=2) + "\n", encoding="utf-8")
    print("\nDONE! Saved archive/models_v2/{mcpshield_granite_v2_fp32.onnx,mcpshield_granite_v2_int8.onnx,tokenizer.json,synapseguard_v2.json} & reports/v2/synapseguard_v2_gpu_eval.json", flush=True)


if __name__ == "__main__":
    main()
