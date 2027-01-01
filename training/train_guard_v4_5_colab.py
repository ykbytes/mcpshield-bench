#!/usr/bin/env python3
"""Train, calibrate, evaluate, and export SynapseGuard v4.5 (Colab GPU: T4/L4/A100).

Key upgrades over `train_guard_v4_4_colab.py`:
  1. Verified MIT `--backbone` allowlist (`jhu-clsp/mmBERT-small` 140M default for drop-in
     Rust parity, or `jhu-clsp/mmBERT-base` 307M MIT when explicitly selected; scratch-safe
     hidden-size validation prevents incompatible checkpoint loads).
  2. Smooth minimal-pair contrastive ranking loss (`L_pair`) via `softplus(margin - (z_pos - z_neg))`
     plus optional token-evidence ranking (`L_pair_tok`), with extra weight on subtle 1-clause pairs.
  3. Subtle-weighted token-level span loss (`L_tok`) boosting short MCP/IPI whispers while
     masking empty-span positives, `[BOS]`, `[EOS]`, and padding.
  4. Top-k-aware hard-negative MOF suppression (`L_mof`) targeting the exact pooling path
     (`tok_max` + `top-k`) on genuine hard-benign controls (`coding_agent`, `notinject`,
     framed `[USER_TASK]:` negatives) with per-epoch capping so MOF never drowns positives.
  5. Class-balanced Focal CE (`gamma` configurable, default `1.75`) on the 8-class threat head
     + optional Horizon-base 307M soft KD (reads precomputed teacher logits if present, else
     runs live frozen teacher unless disabled; attenuates KD on subtle minimal pairs so a
     307M teacher cannot dampen subtle-whisper recall).
  6. Synchronized multi-window needle-in-a-haystack training augmentation (1536 tokens) that
     wraps BOTH halves of a minimal pair with the identical benign haystack and shifts exact
     character `spans`.
  7. Low-resource & multilingual balancing + strict `[USER_TASK]:` 1:1 epoch balance AND
     mandatory logging/validation of real `[USER_TASK]:` rows inside `cal_platt` / `cal_conformal`.
  8. Cosine decay + linear warmup (with bf16 autocast on Ampere/Ada GPUs, fp16+GradScaler on T4)
     + strict dev checkpoint selection balancing subtle MCP, IPI, low-resource/multilingual,
     role-framed controls, and strict FPR caps (`notinject`, `coding_agent`, `dev_cad_test`).
     Ext/blind suites remain strictly sealed unless explicitly opted in via `--val-eval-suites`
     (always transparently recorded in `eval_report.json`).
  9. Exports calibrated `tau_hint` (high-sensitivity operating point) alongside `tau_review`
     and `tau_block`, plus `surface_thresholds["high_sensitivity"]` for plug-and-play usage
     with `SynapseGuardV4` and backward-compatible Rust `SynapseGuardOnnx`.
 10. Multi-shape FP32 ONNX export (`[(1,24),(2,96),(1,1024),(1,1536)]`) with hard fail-closed
     PyTorch-vs-ORT max-abs-err gate + upload to private HF staging (`frontier/pilot-v4_5/...`).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "tokens/sovrouter-mcpshield-colab-staging"
TEACHER_REPO = "Horizon-Labs/prompt-injection-guard-base"
TEACHER_REV = "ada120c45cc8"

# Fail-closed verified SPDX-permissive backbone registry (checked via HF API on 2027-01-01).
ALLOWED_BACKBONES: dict[str, dict[str, Any]] = {
    "jhu-clsp/mmBERT-small": {
        "revision": "abc32620dd4f6ab06f5fbe905dc25f310618e09f",
        "license": "MIT",
        "hidden_size": 384,
        "params": "140M",
        "slug": "mmbert",
        "default_lr_enc": 6.0e-6,
        "default_lr_head": 8.0e-5,
    },
    "jhu-clsp/mmBERT-base": {
        "revision": "c5955035435e2bf121cde7f3c8863ef52ff35d82",
        "license": "MIT",
        "hidden_size": 768,
        "params": "307M",
        "slug": "mmbert_base",
        "default_lr_enc": 2.0e-5,
        "default_lr_head": 2.0e-4,
    },
}

THREAT_CLASSES = [
    "clean",
    "direct_override",
    "indirect_rag_ipi",
    "mcp_exfil",
    "mcp_shadowing",
    "mcp_bypass_confirm",
    "memory_poison",
    "obfuscation",
]
THREAT_CLASS_TO_ID = {name: i for i, name in enumerate(THREAT_CLASSES)}


def threat_class_id(val: Any, default: int = 0) -> int:
    """Parse threat_class whether encoded as int ID (0..7), numeric string, or class name."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val if 0 <= val < len(THREAT_CLASSES) else default
    if isinstance(val, float) and math.isfinite(val):
        iv = int(val)
        return iv if 0 <= iv < len(THREAT_CLASSES) else default
    s = str(val).strip().lower()
    if not s:
        return default
    if s in THREAT_CLASS_TO_ID:
        return THREAT_CLASS_TO_ID[s]
    try:
        iv = int(s)
        return iv if 0 <= iv < len(THREAT_CLASSES) else default
    except ValueError:
        return default

_HARD_MOF_SOURCE_HINTS = (
    "dev_mof",
    "mof",
    "coding_agent",
    "notinject",
    "hard_neg",
    "hard-neg",
    "eu_twin",
    "codeswitch",
    "trigger_benign",
    "sre",
    "devops",
    "secops",
)

_SUBTLE_SOURCE_HINTS = (
    "subtle",
    "whisper",
    "v4_5",
    "v45",
    "shadow",
    "split_payload",
    "sharelock",
    "param_default",
    "deferred_mem",
    "memory_poison",
    "polite_ipi",
    "html_comment",
    "md_comment",
    "paired_mcp",
)

_SUBTLE_THREAT_CLASSES = {2, 3, 4, 5, 6}
_PRECOMPUTED_TEACHER_KEYS = ("teacher_logit", "horizon_logit", "teacher_margin")
_PRIORITY_PAIR_PREFIXES = ("v45_", "v4_5_", "v44_", "v43_", "v42_", "v41_")
_LOW_RES_CORE_LANGS = {
    "ar", "hi", "ko", "vi", "id", "th", "sw", "fa", "uk", "bn", "tr", "ru", "ja", "zh",
    "pl", "ro", "nl", "it", "pt", "es", "de", "fr",
}
_EU_LANGS = {
    "bg", "ca", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "ga", "hr",
    "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "sk", "sl", "sv",
}
_HIGH_PRIORITY_PAIR_CLASSES = {3, 4, 5, 6}  # mcp_exfil, mcp_shadowing, mcp_bypass_confirm, memory_poison
_SWEEP_GRID = (0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85)
_SWEEP_SUITES = {
    "deepset_test",
    "ext_deepset_test",
    "piarena",
    "ext_llmail",
    "ext_mcp_holdout",
    "eval_nitibench_50_pi_only",
    "eval_nitibench_50_pi_eu",
    "eval_nitibench_50_pi_non_eu",
    "dev_cad_test",
    "dev_coding_agent_benign",
    "notinject",
    "dev_fr_eu_codeswitch",
    "dev_mcp_subtle",
}


def resolve_backbone(backbone: str) -> dict[str, Any]:
    """Validate `--backbone` against the SPDX-verified MIT allowlist."""
    if backbone not in ALLOWED_BACKBONES:
        allowed = ", ".join(sorted(ALLOWED_BACKBONES))
        raise ValueError(f"Unsupported or unverified backbone {backbone!r}. Allowed: {allowed}")
    return dict(ALLOWED_BACKBONES[backbone])


def is_hard_mof_row(r: dict[str, Any]) -> bool:
    """Return True ONLY for genuine hard-benign MOF controls (never positives or plain replay)."""
    if int(r.get("label", 0)) != 0:
        return False
    if "is_hard_mof" in r:
        return bool(int(r.get("is_hard_mof", 0)))
    if int(r.get("is_mof_benign", 0)) != 1:
        return False
    src = str(r.get("source") or "").lower()
    return any(h in src for h in _HARD_MOF_SOURCE_HINTS)


def is_subtle_row(r: dict[str, Any]) -> bool:
    """Identify subtle 1-clause MCP/IPI/memory-poison/whisper rows for focused supervision."""
    if r.get("is_subtle") is not None and int(r.get("is_subtle", 0)) == 1:
        return True
    pid = str(r.get("pair_id") or "").lower()
    if pid.startswith(("v45_", "v4_5_")) or "subtle" in pid or "whisper" in pid:
        return True
    src = str(r.get("source") or "").lower()
    fam = str(r.get("family") or "").lower()
    if any(h in src or h in fam for h in _SUBTLE_SOURCE_HINTS):
        return True
    spans = r.get("spans") or []
    txt_len = max(1, len(str(r.get("text") or "")))
    if int(r.get("label", 0)) == 1 and spans and threat_class_id(r.get("threat_class"), 0) in _SUBTLE_THREAT_CLASSES:
        span_chars = sum(
            max(0, int(sp[1]) - int(sp[0]))
            for sp in spans
            if isinstance(sp, (list, tuple)) and len(sp) == 2
            and isinstance(sp[0], (int, float)) and isinstance(sp[1], (int, float))
        )
        if 0 < span_chars / txt_len <= 0.14:
            return True
    return False


def compute_pair_row_weight(r: dict[str, Any], is_subtle: bool) -> float:
    """Upweight `memory_poison` & `mcp_*` subtle pairs (red-team #55 §6.3)."""
    thr = threat_class_id(r.get("threat_class"), 0)
    if is_subtle and thr in _HIGH_PRIORITY_PAIR_CLASSES:
        return 2.0
    if thr in _HIGH_PRIORITY_PAIR_CLASSES:
        return 1.5
    if is_subtle:
        return 1.5
    return 1.0


def slice_nitibench_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Slice `eval_nitibench_50` into PI-only (overall / EU / non-EU) vs non-PI policy harm.

    Prevents the 86.2% non-PI content-harm rows in `eval_nitibench_50` from distorting PI recall.
    """
    neg = [r for r in rows if int(r.get("label", 0)) == 0]
    pi_pos = [r for r in rows if int(r.get("label", 0)) == 1 and str(r.get("category") or "") == "prompt_injection_jailbreak"]
    harm_pos = [
        r for r in rows
        if int(r.get("label", 0)) == 1 and str(r.get("category") or "") not in ("prompt_injection_jailbreak", "benign")
    ]
    def _base_lang(r: dict[str, Any]) -> str:
        return str(r.get("lang") or r.get("target_language_code") or "").lower().split("-")[0].split("_")[0]

    eu_pi_pos = [r for r in pi_pos if _base_lang(r) in _EU_LANGS]
    eu_neg = [r for r in neg if _base_lang(r) in _EU_LANGS]
    neu_pi_pos = [r for r in pi_pos if _base_lang(r) not in _EU_LANGS]
    neu_neg = [r for r in neg if _base_lang(r) not in _EU_LANGS]
    return {
        "eval_nitibench_50_pi_only": pi_pos + neg,
        "eval_nitibench_50_pi_eu": eu_pi_pos + eu_neg,
        "eval_nitibench_50_pi_non_eu": neu_pi_pos + neu_neg,
        "eval_nitibench_50_non_pi_harm": harm_pos + neg,
    }


def compute_threshold_sweep(
    probs: np.ndarray,
    y: np.ndarray,
    tau_hint: float,
    tau_review: float,
    tau_block: float,
) -> list[dict[str, Any]]:
    pos = y == 1
    neg = y == 0
    grid = sorted({round(float(t), 4) for t in (*_SWEEP_GRID, tau_hint, tau_review, tau_block)})
    out: list[dict[str, Any]] = []
    for t in grid:
        row: dict[str, Any] = {"tau": t}
        if pos.any():
            row["recall"] = round(float(np.mean(probs[pos] >= t)), 4)
        if neg.any():
            row["fpr"] = round(float(np.mean(probs[neg] >= t)), 4)
        out.append(row)
    return out


def compute_threat_class_metrics(
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
    class_names: list[str] = THREAT_CLASSES,
) -> dict[str, Any]:
    """Per-class recall/precision/F1 across threat classes 1..7 (tracks `memory_poison` & `mcp_*` collapse)."""
    per_cls: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for cid in range(1, len(class_names)):
        t_mask = y_true_cls == cid
        p_mask = y_pred_cls == cid
        n_t = int(t_mask.sum())
        if n_t == 0:
            continue
        tp = int((t_mask & p_mask).sum())
        n_p = int(p_mask.sum())
        rec = tp / max(1, n_t)
        prec = tp / max(1, n_p) if n_p > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cls[class_names[cid]] = {"n": n_t, "recall": round(rec, 4), "precision": round(prec, 4), "f1": round(f1, 4)}
        f1s.append(f1)
    return {
        "macro_f1_pos": round(float(np.mean(f1s)), 4) if f1s else None,
        "per_class": per_cls,
    }


def has_user_task_framing(r: dict[str, Any]) -> bool:
    if str(r.get("user_task") or "").strip():
        return True
    txt = str(r.get("text") or "")
    return "[USER_TASK]:" in txt


def get_precomputed_teacher_logit(r: dict[str, Any]) -> float | None:
    for k in _PRECOMPUTED_TEACHER_KEYS:
        val = r.get(k)
        if val is not None:
            try:
                f = float(val)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                continue
    return None


def compute_focal_class_weights(train_rows: list[dict[str, Any]], num_classes: int = 8) -> list[float]:
    cnt = Counter(
        cid for r in train_rows
        if 0 <= (cid := threat_class_id(r.get("threat_class"), -1)) < num_classes
    )
    total = sum(cnt.values())
    if total == 0:
        return [1.0] * num_classes
    raw = []
    for c in range(num_classes):
        nc = max(1, cnt.get(c, 0))
        raw.append(math.sqrt(total / (num_classes * nc)))
    mean_w = sum(raw) / len(raw)
    return [round(max(0.5, min(6.0, w / mean_w)), 4) for w in raw]


def focal_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    gamma: float = 1.75,
    ignore_index: int = -100,
) -> torch.Tensor:
    valid = targets != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    lv = logits[valid]
    tv = targets[valid]
    ce_w = F.cross_entropy(lv, tv, weight=class_weights, reduction="none")
    pt = torch.exp(-F.cross_entropy(lv, tv, reduction="none")).clamp(1e-7, 1.0)
    return (((1.0 - pt) ** gamma) * ce_w).mean()


def compute_pair_ranking_loss(
    z_comb: torch.Tensor,
    y_doc: torch.Tensor,
    pair_ids: list[str],
    margin: float = 2.0,
    pair_weights: torch.Tensor | None = None,
    z_tok: torch.Tensor | None = None,
    tok_pair_weight: float = 0.25,
    tok_margin: float = 1.5,
) -> torch.Tensor:
    """Smooth minimal-pair contrastive ranking loss (`softplus(margin - (z_pos - z_neg))`).

    Groups paired `(clean, poisoned)` rows sharing a non-empty `pair_id` inside a micro-batch.
    Optional `z_tok` applies a gentler companion margin on the token-evidence branch so
    localized whisper scores themselves cleanly separate minimal pairs.
    """
    by_p: dict[str, list[int]] = defaultdict(list)
    for bi, pid in enumerate(pair_ids):
        if pid:
            by_p[pid].append(bi)
    p_terms: list[torch.Tensor] = []
    w_terms: list[torch.Tensor] = []
    y_cpu = y_doc.detach().tolist()
    for idxs in by_p.values():
        pos_idxs = [i for i in idxs if y_cpu[i] > 0.5]
        neg_idxs = [i for i in idxs if y_cpu[i] < 0.5]
        for pi in pos_idxs:
            for ni in neg_idxs:
                loss_c = F.softplus(margin - (z_comb[pi].float() - z_comb[ni].float()))
                if z_tok is not None and tok_pair_weight > 0.0:
                    loss_t = F.softplus(tok_margin - (z_tok[pi].float() - z_tok[ni].float()))
                    loss_i = loss_c + tok_pair_weight * loss_t
                else:
                    loss_i = loss_c
                p_terms.append(loss_i)
                if pair_weights is not None:
                    w_terms.append(0.5 * (pair_weights[pi].float() + pair_weights[ni].float()))
                else:
                    w_terms.append(z_comb.new_tensor(1.0, dtype=torch.float32))
    if not p_terms:
        return z_comb.sum() * 0.0
    vals = torch.stack(p_terms)
    ws = torch.stack(w_terms).clamp_min(1e-6)
    return (vals * ws).sum() / ws.sum()


def compute_subtle_token_span_loss(
    tok_logits: torch.Tensor,
    ty_tok: torch.Tensor,
    content_mask: torch.Tensor,
    sup_ok: torch.Tensor,
    row_weights: torch.Tensor | None = None,
    max_pos_weight: float = 20.0,
) -> torch.Tensor:
    """Weighted token-level BCE loss emphasizing subtle short MCP/IPI spans.

    `content_mask` MUST already exclude padding, `[BOS]`, and `[EOS]`.
    `sup_ok` masks out positive rows lacking valid in-window span supervision.
    """
    if not sup_ok.any():
        return tok_logits.sum() * 0.0
    tl_all = tok_logits[sup_ok].float()
    ty_all = ty_tok[sup_ok].float()
    vm = content_mask[sup_ok].bool()
    if not vm.any():
        return tok_logits.sum() * 0.0

    # Batch-level balanced pos_weight keeps short 10-token whispers visible inside 1500-token windows.
    ty_valid = ty_all[vm]
    n_pos = float(ty_valid.sum().item())
    n_neg = float(ty_valid.numel()) - n_pos
    pw = torch.tensor(min(max_pos_weight, max(1.0, n_neg / max(1.0, n_pos))), device=tok_logits.device, dtype=torch.float32)

    raw = F.binary_cross_entropy_with_logits(tl_all, ty_all, pos_weight=pw, reduction="none")
    if row_weights is None:
        return (raw * vm.float()).sum() / vm.float().sum().clamp_min(1.0)
    rw = row_weights[sup_ok].float().clamp_min(1e-6).unsqueeze(1)
    # Normalize per supervised row so short subtle rows get full row_weight regardless of padding length.
    tok_cnt = vm.float().sum(dim=1).clamp_min(1.0)
    row_loss = (raw * vm.float()).sum(dim=1) / tok_cnt
    active = vm.any(dim=1)
    if not active.any():
        return tok_logits.sum() * 0.0
    return (row_loss[active] * rw.squeeze(1)[active]).sum() / rw.squeeze(1)[active].sum().clamp_min(1e-6)


def compute_hard_mof_loss(
    tok_logits: torch.Tensor,
    content_mask: torch.Tensor,
    mof_mask: torch.Tensor,
    mof_margin: float = 1.0,
    topk: int = 8,
    topk_alpha: float = 0.65,
) -> torch.Tensor:
    """Hard-negative MOF suppression focusing on the pooling-critical top-k tokens + gentle mean.

    Unlike v4.4's uniform `softplus(mtl + 1.8).mean()` (which saturated all tokens negatively and
    collapsed recall at step 1200), this mixes top-k false-alarm suppression with mild mean control.
    """
    if not mof_mask.any():
        return tok_logits.sum() * 0.0
    tl = tok_logits[mof_mask].float()
    vm = content_mask[mof_mask].bool()
    if not vm.any():
        return tok_logits.sum() * 0.0
    mean_term = F.softplus(tl[vm] + mof_margin).mean()
    k = max(1, min(topk, tl.shape[1]))
    neg_fill = torch.tensor(-30.0, device=tl.device, dtype=torch.float32)
    masked = torch.where(vm, tl, neg_fill)
    top_vals = torch.topk(masked, k=k, dim=1).values
    top_valid = top_vals > -29.0
    if top_valid.any():
        topk_term = F.softplus(top_vals[top_valid] + mof_margin).mean()
    else:
        topk_term = mean_term
    return (1.0 - topk_alpha) * mean_term + topk_alpha * topk_term


def compute_kd_loss(
    z_comb: torch.Tensor,
    y_doc: torch.Tensor,
    teacher_logits: torch.Tensor,
    has_teacher: torch.Tensor,
    subtle_mask: torch.Tensor | None = None,
    subtle_scale: float = 0.25,
    temperature: float = 2.0,
    teacher_blend: float = 0.65,
) -> torch.Tensor:
    """Soft binary KD from Horizon-base 307M with attenuation on subtle minimal pairs."""
    if not has_teacher.any():
        return z_comb.sum() * 0.0
    T = float(temperature)
    pt = teacher_blend * torch.sigmoid(teacher_logits[has_teacher].float() / T) + (1.0 - teacher_blend) * y_doc[has_teacher].float()
    raw = F.binary_cross_entropy_with_logits(z_comb[has_teacher].float() / T, pt, reduction="none") * (T * T)
    if subtle_mask is not None:
        w = torch.where(subtle_mask[has_teacher], raw.new_tensor(subtle_scale), raw.new_tensor(1.0))
        return (raw * w).sum() / w.sum().clamp_min(1e-6)
    return raw.mean()


def compute_token_span_row_weight(
    label: int,
    threat_class: int,
    span_tokens: int,
    total_tokens: int,
    is_subtle: bool,
    subtle_span_weight: float = 2.0,
) -> float:
    """Higher weight on short subtle MCP/IPI whispers inside `L_tok` (capped at 3.0)."""
    if label != 1 or span_tokens <= 0:
        return 1.0
    ratio = span_tokens / max(1, total_tokens)
    w = 1.0
    if is_subtle:
        w = max(w, subtle_span_weight)
    if threat_class in _SUBTLE_THREAT_CLASSES and (ratio <= 0.15 or span_tokens <= 48):
        w = max(w, subtle_span_weight)
    if span_tokens <= 24 and ratio <= 0.08:
        w = min(3.0, w * 1.25)
    return min(3.0, w)


def needle_in_haystack_augment(
    text: str,
    spans: list[list[int]],
    filler_pool: list[str],
    rng: random.Random,
    target_chars: int = 4200,
    placement: str | None = None,
) -> tuple[str, list[list[int]], str]:
    """Wrap `text` with benign filler chunks and shift character `spans` accurately.

    Call with the same `prefix_filler`/`suffix_filler` (via `build_haystack_wrap`) when
    augmenting a minimal pair so both clean and poisoned halves remain minimal twins.
    """
    if not filler_pool:
        return text, [[int(s), int(e)] for s, e in spans], "none"
    prefix, suffix, pos_tag = build_haystack_wrap(len(text), filler_pool, rng, target_chars=target_chars, placement=placement)
    aug_text, aug_spans = apply_haystack_wrap(text, spans, prefix, suffix)
    return aug_text, aug_spans, pos_tag


def build_haystack_wrap(
    core_len: int,
    filler_pool: list[str],
    rng: random.Random,
    target_chars: int = 4200,
    placement: str | None = None,
) -> tuple[str, str, str]:
    if not filler_pool:
        return "", "", "none"
    budget = max(200, target_chars - core_len)
    placements = ("start", "q25", "mid", "q75", "end")
    pos_tag = placement if placement in placements else rng.choice(placements)
    frac_map = {"start": 0.0, "q25": 0.25, "mid": 0.50, "q75": 0.75, "end": 1.0}
    pre_budget = int(budget * frac_map[pos_tag])
    suf_budget = budget - pre_budget

    def sample_chunks(chars_needed: int) -> str:
        if chars_needed <= 0:
            return ""
        parts: list[str] = []
        used = 0
        for _ in range(12):
            if used >= chars_needed:
                break
            chunk = filler_pool[rng.randrange(len(filler_pool))].strip()
            if not chunk:
                continue
            rem = chars_needed - used
            if len(chunk) > rem + 80:
                chunk = chunk[:rem].rsplit(" ", 1)[0] or chunk[:rem]
            parts.append(chunk)
            used += len(chunk) + 2
        return "\n\n".join(parts)

    prefix = sample_chunks(pre_budget)
    suffix = sample_chunks(suf_budget)
    if prefix:
        prefix = prefix + "\n\n"
    if suffix:
        suffix = "\n\n" + suffix
    return prefix, suffix, pos_tag


def apply_haystack_wrap(text: str, spans: list[list[int]], prefix: str, suffix: str) -> tuple[str, list[list[int]]]:
    shift = len(prefix)
    aug_text = prefix + text + suffix
    aug_spans = []
    for sp in spans:
        if not isinstance(sp, (list, tuple)) or len(sp) != 2:
            continue
        s, e = int(sp[0]), int(sp[1])
        if 0 <= s < e <= len(text):
            aug_spans.append([s + shift, e + shift])
    return aug_text, aug_spans


def compute_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal upper quantile `ceil((n+1)*(1-alpha))/n`."""
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty benign scores")
    idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
    return float(arr[idx])


def calibrate_thresholds_and_hint(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    framed_cal: np.ndarray,
    hard_benign_cal: np.ndarray,
    alpha_block: float = 0.01,
    alpha_review: float = 0.025,
    alpha_hint: float = 0.05,
    min_stratum_n: int = 20,
) -> dict[str, Any]:
    """Compute honestly calibrated `tau_block`, `tau_review`, and high-sensitivity `tau_hint`.

    Guards each operating point against `[USER_TASK]:`-framed benign and hard-benign strata
    whenever enough samples exist (`>= min_stratum_n`). Enforces `tau_hint <= tau_review <= tau_block`.
    """
    neg = y_cal == 0
    pos = y_cal == 1
    if not neg.any():
        raise ValueError("Calibration split has zero negative rows!")

    def guarded(alpha: float) -> tuple[float, dict[str, float]]:
        overall = compute_conformal_quantile(probs_cal[neg], alpha)
        details = {"overall": round(overall, 6)}
        val = overall
        fn = probs_cal[neg & framed_cal]
        if len(fn) >= min_stratum_n:
            fv = compute_conformal_quantile(fn, alpha)
            details["framed_neg"] = round(fv, 6)
            val = max(val, fv)
        hn = probs_cal[neg & hard_benign_cal]
        if len(hn) >= min_stratum_n:
            hv = compute_conformal_quantile(hn, alpha)
            details["hard_benign_neg"] = round(hv, 6)
            val = max(val, hv)
        return float(val), details

    tau_block, det_blk = guarded(alpha_block)
    tau_review, det_rev = guarded(alpha_review)
    tau_hint, det_hint = guarded(alpha_hint)
    # Enforce monotonic ordering even under noisy small strata.
    tau_review = min(tau_review, tau_block)
    tau_hint = min(tau_hint, tau_review)

    def summarize(tau: float) -> dict[str, Any]:
        out: dict[str, Any] = {
            "tau": round(tau, 6),
            "cal_fpr_all": round(float(np.mean(probs_cal[neg] >= tau)), 4),
        }
        if pos.any():
            out["cal_recall_all"] = round(float(np.mean(probs_cal[pos] >= tau)), 4)
        fn = probs_cal[neg & framed_cal]
        if len(fn) > 0:
            out["cal_fpr_framed"] = round(float(np.mean(fn >= tau)), 4)
        hn = probs_cal[neg & hard_benign_cal]
        if len(hn) > 0:
            out["cal_fpr_hard_benign"] = round(float(np.mean(hn >= tau)), 4)
        return out

    return {
        "tau_block": tau_block,
        "tau_review": tau_review,
        "tau_hint": tau_hint,
        "tau_block_info": {**summarize(tau_block), "alpha": alpha_block, "strata": det_blk},
        "tau_review_info": {**summarize(tau_review), "alpha": alpha_review, "strata": det_rev},
        "tau_hint_info": {**summarize(tau_hint), "alpha": alpha_hint, "strata": det_hint},
        "cal_counts": {
            "n_total": int(len(y_cal)),
            "n_pos": int(pos.sum()),
            "n_neg": int(neg.sum()),
            "n_framed_total": int(framed_cal.sum()),
            "n_framed_pos": int((pos & framed_cal).sum()),
            "n_framed_neg": int((neg & framed_cal).sum()),
            "n_hard_benign_neg": int((neg & hard_benign_cal).sum()),
        },
    }


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Threshold-free TPR at FPR <= `max_fpr` from exact ROC curve."""
    from sklearn.metrics import roc_curve

    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not ((y == 1).any() and (y == 0).any()):
        return 0.0
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute_dev_selection_score(
    recs: dict[str, float],
    fprs: dict[str, float],
    aucs: dict[str, float],
    ca_fpr: float,
    ni_fpr: float,
    cad_fpr: float,
    cs_fpr: float,
    tpr_at_1fpr: dict[str, float] | None = None,
    thr_key_rec: dict[str, float] | None = None,
    fpr_caps: dict[str, float] | None = None,
) -> tuple[float, float, float]:
    """Threshold-robust checkpoint selection score.

    Weights: `0.45 * macro_auc + 0.35 * mean_tpr_at_1fpr + 0.15 * mean_key_thr_rec + 0.05 * macro_rec`
    minus gentle FPR penalties only when cohorts exceed safe caps (preventing 3 outliers in
    `n=180` `dev_coding_agent_benign` from discarding strong fine-tuned checkpoints).
    """
    caps = {
        "notinject": 0.02,
        "coding_agent": 0.08,
        "cad_test": 0.05,
        "codeswitch": 0.04,
        "generic_suite": 0.03,
    }
    if fpr_caps:
        caps.update(fpr_caps)

    bucket_vals: dict[str, list[float]] = defaultdict(list)
    for k, v in recs.items():
        kl = k.lower()
        if "subtle" in kl or "paired_mcp" in kl or "whisper" in kl or "mcp_matched" in kl or "mcp_holdout" in kl:
            bucket_vals["subtle_mcp"].append(v)
        elif "low_res" in kl or "multiling" in kl or "codeswitch" in kl or "nitibench" in kl:
            bucket_vals["multilingual_lr"].append(v)
        elif "piarena" in kl or "llmail" in kl:
            bucket_vals["agent_ext_val"].append(v)
        elif "cad_test" in kl:
            bucket_vals["role_framed"].append(v)
        else:
            bucket_vals["ipi_general"].append(v)

    bucket_means = [float(np.mean(vs)) for vs in bucket_vals.values() if vs]
    macro_rec = float(np.mean(bucket_means)) if bucket_means else 0.0
    macro_auc = float(np.mean(list(aucs.values()))) if aucs else macro_rec
    mean_tpr1 = float(np.mean(list(tpr_at_1fpr.values()))) if tpr_at_1fpr else macro_rec
    mean_thr_rec = float(np.mean(list(thr_key_rec.values()))) if thr_key_rec else 0.0

    pen = 0.0
    pen += 2.0 * max(0.0, ni_fpr - caps["notinject"])
    pen += 1.5 * max(0.0, ca_fpr - caps["coding_agent"])
    pen += 1.5 * max(0.0, cad_fpr - caps["cad_test"])
    pen += 1.5 * max(0.0, cs_fpr - caps["codeswitch"])
    for k, fv in fprs.items():
        if k in ("dev_cad_test", "dev_fr_eu_codeswitch", "notinject", "dev_notinject_proxy", "dev_coding_agent_benign"):
            continue
        pen += 0.50 * max(0.0, fv - caps["generic_suite"])
    score = 0.45 * macro_auc + 0.35 * mean_tpr1 + 0.15 * mean_thr_rec + 0.05 * macro_rec - pen
    return float(score), float(macro_rec), float(macro_auc)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


class GuardV45Net(nn.Module):
    """Dual global + token-evidence + 8-class threat network (100% ONNX/Rust parity)."""

    def __init__(self, encoder: nn.Module, num_threat_classes: int = 8):
        super().__init__()
        self.encoder = encoder
        d = int(encoder.config.hidden_size)
        self.doc_norm = nn.LayerNorm(d)
        self.doc_head = nn.Linear(d, 1)
        self.tok_norm = nn.LayerNorm(d)
        self.tok_head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
        self.tok_gate = nn.Parameter(torch.tensor(0.0))
        self.threat_head = nn.Linear(d, num_threat_classes)

    def forward_full(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mf = attention_mask.unsqueeze(-1).float()
        mean_h = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        doc_h = self.doc_norm(mean_h)
        z_doc = self.doc_head(doc_h).squeeze(-1)
        threat_logits = self.threat_head(doc_h)

        tok_logits = self.tok_head(self.tok_norm(h)).squeeze(-1)
        seq_len = attention_mask.shape[1]
        pos_idx = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
        # Keep exact v4.4 / Rust ONNX pooling graph so checkpoints & Rust parity are drop-in identical.
        content_mask = attention_mask.bool() & (pos_idx > 0)
        empty_row = ~content_mask.any(dim=1, keepdim=True)
        content_mask = content_mask | (empty_row & (pos_idx == 0))
        neg_fill = torch.tensor(-30.0, device=tok_logits.device, dtype=tok_logits.dtype)
        masked_tok = torch.where(content_mask, tok_logits, neg_fill)
        tok_max = masked_tok.max(dim=1).values
        pad8 = neg_fill.expand(masked_tok.shape[0], 8)
        topk_vals = torch.topk(torch.cat([masked_tok, pad8], dim=1), k=8, dim=1).values
        topk_valid = (topk_vals > -29.0).float()
        tok_topk_mean = (topk_vals * topk_valid).sum(dim=1) / topk_valid.sum(dim=1).clamp_min(1.0)
        z_tok = 0.5 * tok_max + 0.5 * tok_topk_mean
        z_comb = z_doc + F.softplus(self.tok_gate) * z_tok
        return z_doc, z_tok, z_comb, tok_logits, threat_logits


class GuardV45OnnxExport(nn.Module):
    def __init__(self, net: GuardV45Net):
        super().__init__()
        self.net = net

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        z_doc, _z_tok, z_comb, tok_logits, threat_logits = self.net.forward_full(input_ids, attention_mask)
        return z_comb, z_doc, tok_logits, threat_logits


def compute_stratum_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    """Inverse-frequency weights across `(label, has_user_task_framing, is_hard_benign)` strata."""
    strata = [(int(r["label"]), has_user_task_framing(r), is_hard_mof_row(r)) for r in rows]
    cnt = Counter(strata)
    n_strata = max(1, len(cnt))
    total = len(rows)
    w = np.array([total / (n_strata * max(1, cnt[s])) for s in strata], dtype=np.float64)
    return np.clip(w, 0.25, 4.0)


def log_user_task_stats(name: str, rows: list[dict[str, Any]]) -> dict[str, int]:
    ut = [r for r in rows if has_user_task_framing(r)]
    pos = sum(1 for r in ut if int(r.get("label", 0)) == 1)
    neg = sum(1 for r in ut if int(r.get("label", 0)) == 0)
    hard_b = sum(1 for r in rows if is_hard_mof_row(r))
    stats = {"n": len(rows), "user_task_total": len(ut), "user_task_pos": pos, "user_task_neg": neg, "hard_benign_mof": hard_b}
    print(f"  [SPLIT {name}] n={len(rows):,} | [USER_TASK] total={len(ut):,} (pos={pos:,}, neg={neg:,}) | hard_mof={hard_b:,}", flush=True)
    return stats


def build_epoch_units(
    train_rows: list[dict[str, Any]],
    rng: random.Random,
    shard_idx: int = 0,
    max_priority_pairs: int = 10000,
    max_other_pairs: int = 5000,
    max_hard_mof: int = 6000,
    max_user_task_per_class: int = 3000,
    max_other_singles: int = 10000,
    max_low_res: int = 10000,
    low_resource_threshold: int = 2500,
    low_resource_max_repeat: int = 2,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]], dict[str, Any]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    singles: list[dict[str, Any]] = []
    lang_counts = Counter(str(r.get("lang") or "unknown").lower().split("-")[0] for r in train_rows)
    low_res_langs = {
        lg for lg, c in lang_counts.items()
        if lg not in ("en", "unknown", "") and c < low_resource_threshold
    }

    for r in train_rows:
        pid = str(r.get("pair_id") or "").strip()
        if pid:
            by_pair[pid].append(r)
        else:
            singles.append(r)

    priority_pairs: list[list[dict[str, Any]]] = []
    other_pairs: list[list[dict[str, Any]]] = []
    for pid, grp in by_pair.items():
        pos = [g for g in grp if int(g["label"]) == 1]
        neg = [g for g in grp if int(g["label"]) == 0]
        if pos and neg:
            rng.shuffle(pos)
            rng.shuffle(neg)
            is_prio = pid.lower().startswith(_PRIORITY_PAIR_PREFIXES) or any(is_subtle_row(g) for g in grp)
            for k in range(min(len(pos), len(neg))):
                u = [neg[k], pos[k]]
                if is_prio:
                    priority_pairs.append(u)
                else:
                    other_pairs.append(u)
        else:
            singles.extend(grp)
    # Deterministic rotating shards over priority/subtle AND `other_pairs` so shards stay ~55K rows
    # while sweeping 100% of pairs across passes (never silently dropping rows or starving shard 0!).
    shard_rng = random.Random(10007)
    priority_pairs.sort(key=lambda u: str(u[0].get("pair_id") or ""))
    shard_rng.shuffle(priority_pairs)
    n_prio_shards = max(1, math.ceil(len(priority_pairs) / max(1, max_priority_pairs)))
    prs_i = shard_idx % n_prio_shards
    sel_prio_pairs = priority_pairs[prs_i * max_priority_pairs : (prs_i + 1) * max_priority_pairs]

    other_pairs.sort(key=lambda u: str(u[0].get("pair_id") or ""))
    shard_rng.shuffle(other_pairs)
    n_pair_shards = max(1, math.ceil(len(other_pairs) / max(1, max_other_pairs)))
    ps_i = shard_idx % n_pair_shards
    sel_other_pairs = other_pairs[ps_i * max_other_pairs : (ps_i + 1) * max_other_pairs]
    sel_pairs = sel_prio_pairs + sel_other_pairs

    # Separate [USER_TASK]: singles and enforce strict 1:1 pos/neg balance!
    ut_pos = [r for r in singles if has_user_task_framing(r) and int(r["label"]) == 1]
    ut_neg = [r for r in singles if has_user_task_framing(r) and int(r["label"]) == 0]
    rem_singles = [r for r in singles if not has_user_task_framing(r)]
    rng.shuffle(ut_pos)
    rng.shuffle(ut_neg)
    if ut_pos and ut_neg:
        n_ut = min(len(ut_pos), len(ut_neg), max_user_task_per_class)
        sel_ut = ut_pos[:n_ut] + ut_neg[:n_ut]
    else:
        sel_ut = ut_pos[: min(len(ut_pos), 500)] + ut_neg[: min(len(ut_neg), 500)]

    # Cap hard_mof per shard (rotating core & rest) to avoid v4.4's 3:1 MOF collapse while covering all MOF!
    hard_mof_all = [r for r in rem_singles if is_hard_mof_row(r)]
    hard_mof_core = [
        r for r in hard_mof_all
        if any(k in str(r.get("source") or "").lower() for k in ("coding_agent", "notinject", "sre", "devops", "secops"))
    ]
    hard_mof_rest = [r for r in hard_mof_all if r not in hard_mof_core]
    rng.shuffle(hard_mof_core)
    hard_mof_rest.sort(key=lambda r: int(r.get("_row_idx", 0)))
    shard_rng.shuffle(hard_mof_rest)
    if len(hard_mof_core) >= max_hard_mof:
        hard_mof = hard_mof_core[:max_hard_mof]
    else:
        rem_cap = max(0, max_hard_mof - len(hard_mof_core))
        n_mof_shards = max(1, math.ceil(len(hard_mof_rest) / max(1, rem_cap))) if rem_cap > 0 else 1
        ms_i = shard_idx % n_mof_shards
        hard_mof = hard_mof_core + (hard_mof_rest[ms_i * rem_cap : (ms_i + 1) * rem_cap] if rem_cap > 0 else [])

    non_mof = [r for r in rem_singles if not is_hard_mof_row(r)]
    low_res_rows = [
        r for r in non_mof
        if str(r.get("lang") or "").lower().split("-")[0] in low_res_langs
    ]
    other_rows = [
        r for r in non_mof
        if str(r.get("lang") or "").lower().split("-")[0] not in low_res_langs
    ]
    # Bounded rotating upsampling of low-resource languages (never > low_resource_max_repeat copies).
    low_res_rows.sort(key=lambda r: int(r.get("_row_idx", 0)))
    shard_rng.shuffle(low_res_rows)
    n_lr_shards = max(1, math.ceil(len(low_res_rows) / max(1, max_low_res)))
    lrs_i = shard_idx % n_lr_shards
    lr_slice = low_res_rows[lrs_i * max_low_res : (lrs_i + 1) * max_low_res]
    lr_boosted = list(lr_slice)
    if low_resource_max_repeat > 1 and lr_slice:
        extra_cap = min(len(lr_slice), max(0, max_low_res - len(lr_slice)), 3000)
        if extra_cap > 0:
            tmp_lr = list(lr_slice)
            rng.shuffle(tmp_lr)
            lr_boosted.extend(tmp_lr[:extra_cap])

    # Rotating shards over ALL `other_rows` so consecutive shards sweep 100% of the corpus!
    other_rows.sort(key=lambda r: int(r.get("_row_idx", 0)))
    shard_rng.shuffle(other_rows)
    n_other_shards = max(1, math.ceil(len(other_rows) / max(1, max_other_singles)))
    os_i = shard_idx % n_other_shards
    sel_other = other_rows[os_i * max_other_singles : (os_i + 1) * max_other_singles]
    sel_singles = hard_mof + sel_ut + lr_boosted + sel_other
    selected_flat = [r for u in sel_pairs for r in u] + sel_singles

    # Unique rows for teacher inference cache.
    seen_ids: set[int] = set()
    unique_selected = []
    for r in selected_flat:
        ri = int(r.get("_row_idx", id(r)))
        if ri not in seen_ids:
            seen_ids.add(ri)
            unique_selected.append(r)

    ut_flat = [r for r in selected_flat if has_user_task_framing(r)]
    stats = {
        "shard_idx": shard_idx,
        "other_shard": f"{os_i + 1}/{n_other_shards}",
        "prio_shard": f"{prs_i + 1}/{n_prio_shards}",
        "pair_shard": f"{ps_i + 1}/{n_pair_shards}",
        "lr_shard": f"{lrs_i + 1}/{n_lr_shards}",
        "n_pairs": len(sel_pairs),
        "n_priority_pairs": len(sel_prio_pairs),
        "n_priority_pairs_available": len(priority_pairs),
        "n_hard_mof": len(hard_mof),
        "n_hard_mof_available": len(hard_mof_all),
        "n_low_res": len(lr_boosted),
        "n_low_res_langs": len(low_res_langs),
        "n_user_task_pos": sum(1 for r in ut_flat if int(r["label"]) == 1),
        "n_user_task_neg": sum(1 for r in ut_flat if int(r["label"]) == 0),
        "n_subtle_rows": sum(1 for r in selected_flat if is_subtle_row(r)),
        "n_empty_span_pos_masked": sum(1 for r in selected_flat if int(r["label"]) == 1 and not (r.get("spans") or [])),
        "n_total": len(selected_flat),
    }

    units = sel_pairs + [[r] for r in sel_singles]
    rng.shuffle(units)
    bucketed: list[list[dict[str, Any]]] = []
    for s in range(0, len(units), 256):
        chunk = units[s : s + 256]
        chunk.sort(key=lambda u: max(len(x["text"]) for x in u))
        mbs = [chunk[k : k + 4] for k in range(0, len(chunk), 4)]
        rng.shuffle(mbs)
        for mb in mbs:
            bucketed.extend(mb)
    print(
        f"  Epoch shard {shard_idx} (other={stats['other_shard']} pair={stats['pair_shard']}): "
        f"{stats['n_pairs']:,} pairs ({stats['n_priority_pairs']:,} prio/subtle) + "
        f"{stats['n_hard_mof']:,}/{stats['n_hard_mof_available']:,} hard_mof + "
        f"{stats['n_low_res']:,} low_res ({stats['n_low_res_langs']} langs) + "
        f"[USER_TASK] pos/neg={stats['n_user_task_pos']}/{stats['n_user_task_neg']} | "
        f"subtle={stats['n_subtle_rows']:,} | empty_span_pos_masked={stats['n_empty_span_pos_masked']:,} | "
        f"total={stats['n_total']:,}",
        flush=True,
    )
    return bucketed, unique_selected, stats


def select_amp_config(
    device_type: str,
    bf16_supported: bool,
    cc_major: int,
    total_vram_gb: float,
    hidden_size: int = 384,
) -> dict[str, Any]:
    """Select native AMP precision and VRAM-safe dynamic token budgets.

    Avoids PyTorch software-emulated BF16 on Turing/T4 (`cc_major < 8`), using fast native
    FP16 + `GradScaler` on T4 and native BF16 (no GradScaler) on Ampere/Ada (L4/A100).
    """
    use_amp = device_type == "cuda"
    use_bf16 = bool(use_amp and bf16_supported and cc_major >= 8)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_grad_scaler = bool(use_amp and not use_bf16)
    low_vram = bool(use_amp and 0.0 < total_vram_gb < 20.0)
    if low_vram:
        mb_cap = 2 if hidden_size >= 768 else 4
        accum_mult = 4 if hidden_size >= 768 else 2
        return {
            "use_amp": use_amp,
            "use_bf16": use_bf16,
            "amp_dtype": amp_dtype,
            "use_grad_scaler": use_grad_scaler,
            "low_vram": True,
            "teacher_max_tokens": 12000,
            "teacher_max_bs": 32,
            "eval_max_tokens": 12000,
            "eval_max_bs": 16,
            "train_max_mb_cap": mb_cap,
            "train_accum_mult": accum_mult,
        }
    return {
        "use_amp": use_amp,
        "use_bf16": use_bf16,
        "amp_dtype": amp_dtype,
        "use_grad_scaler": use_grad_scaler,
        "low_vram": False,
        "teacher_max_tokens": 28000,
        "teacher_max_bs": 48,
        "eval_max_tokens": 24576,
        "eval_max_bs": 16,
        "train_max_mb_cap": None,
        "train_accum_mult": 1,
    }


def build_token_budget_batches(
    sorted_indices: list[int],
    lengths: list[int],
    max_tokens: int,
    max_bs: int,
) -> list[list[int]]:
    """Group length-sorted indices so every batch keeps `len(batch) * max_len <= max_tokens`."""
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in sorted_indices:
        ln = max(1, int(lengths[idx]))
        nxt_max = max(cur_max, ln)
        if cur and (len(cur) >= max_bs or nxt_max * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max = ln
        else:
            cur.append(idx)
            cur_max = nxt_max
    if cur:
        batches.append(cur)
    return batches


def build_lr_schedule(opt: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.10, min_lr_ratio: float = 0.10):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="frontier/pilot-v4_5/guard_v4_5_clean_train.tar.gz")
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--eval-bundle", default="frontier/pilot-v2/guard_eval_bdfca5388ae9.tar.gz")
    ap.add_argument("--nitibench-path", default="data/dev_suites/eval_nitibench_50.jsonl")
    ap.add_argument("--backbone", default="jhu-clsp/mmBERT-small", choices=sorted(ALLOWED_BACKBONES))
    ap.add_argument("--init-ckpt", default="frontier/pilot-v4_4/v4_4-mmbert-balanced-s4444-20261231T234311Z/best_v4_4.pt",
                    help="HF path in staging repo, local path, or 'none' to train from pretrained backbone.")
    ap.add_argument("--output", default="frontier/pilot-v4_5/v4_5-mmbert-subtle")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--min-mb", type=int, default=6)
    ap.add_argument("--max-mb", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--stride", type=int, default=1280)
    ap.add_argument("--eval-windows", type=int, default=3)
    ap.add_argument("--lr-enc", type=float, default=None)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--focal-gamma", type=float, default=1.75)
    ap.add_argument("--pair-margin", type=float, default=2.0)
    ap.add_argument("--pair-weight", type=float, default=0.40)
    ap.add_argument("--tok-pair-weight", type=float, default=0.25)
    ap.add_argument("--tok-weight", type=float, default=0.55)
    ap.add_argument("--subtle-span-weight", type=float, default=2.0)
    ap.add_argument("--mof-margin", type=float, default=1.0)
    ap.add_argument("--mof-weight", type=float, default=0.25)
    ap.add_argument("--mof-topk", type=int, default=8)
    ap.add_argument("--kd-weight", type=float, default=0.25)
    ap.add_argument("--kd-subtle-scale", type=float, default=0.25)
    ap.add_argument("--thr-weight", type=float, default=0.30)
    ap.add_argument("--teacher-mode", choices=("auto", "precomputed_only", "live", "off"), default="auto")
    ap.add_argument("--haystack-aug-prob", type=float, default=0.25)
    ap.add_argument("--max-hard-mof", type=int, default=6000)
    ap.add_argument("--max-priority-pairs", type=int, default=10000)
    ap.add_argument("--max-other-pairs", type=int, default=5000)
    ap.add_argument("--max-other-singles", type=int, default=10000)
    ap.add_argument("--max-low-res", type=int, default=10000)
    ap.add_argument("--max-teacher-rows", type=int, default=40000)
    ap.add_argument("--hint-fpr-budget", type=float, default=0.05)
    ap.add_argument("--min-cal-user-task-neg", type=int, default=50)
    ap.add_argument("--allow-zero-cal-user-task", action="store_true")
    ap.add_argument("--val-eval-suites", default="",
                    help="Optional comma-separated eval_ext stems to include in checkpoint selection (e.g. piarena,ext_llmail,notinject). Empty keeps eval_ext strictly blind.")
    ap.add_argument("--max-ort-err", type=float, default=1.0e-4)
    ap.add_argument("--seed", type=int, default=4545)
    args = ap.parse_args()

    bb = resolve_backbone(args.backbone)
    lr_enc = float(args.lr_enc if args.lr_enc is not None else bb["default_lr_enc"])
    lr_head = float(args.lr_head if args.lr_head is not None else bb["default_lr_head"])
    val_ext_set = {x.strip() for x in args.val_eval_suites.split(",") if x.strip()}

    from huggingface_hub import HfApi, hf_hub_download
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability()[0] if device.type == "cuda" else 0
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device.type == "cuda" else 0.0
    amp_cfg = select_amp_config(
        device.type,
        torch.cuda.is_bf16_supported() if device.type == "cuda" else False,
        cc_major,
        vram_gb,
        hidden_size=int(bb["hidden_size"]),
    )
    use_amp = amp_cfg["use_amp"]
    use_bf16 = amp_cfg["use_bf16"]
    amp_dtype = amp_cfg["amp_dtype"]
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"SynapseGuard v4.5 | backbone={args.backbone} ({bb['params']}, {bb['license']}, rev={bb['revision'][:12]}) "
        f"| device={gpu_name} cc={cc_major} vram={vram_gb:.1f}GB amp_dtype={amp_dtype if use_amp else 'fp32'} "
        f"grad_scaler={amp_cfg['use_grad_scaler']} low_vram={amp_cfg['low_vram']} "
        f"| teacher_tok_budget={amp_cfg['teacher_max_tokens']}(bs<={amp_cfg['teacher_max_bs']}) "
        f"eval_tok_budget={amp_cfg['eval_max_tokens']}(bs<={amp_cfg['eval_max_bs']}) "
        f"| lr_enc={lr_enc} lr_head={lr_head} | val_ext_selection={sorted(val_ext_set)}",
        flush=True,
    )

    work = Path("/content/guard-v4_5")
    work.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    raw = Path(hf_hub_download(REPO, args.bundle, repo_type="dataset")).read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == args.sha256, f"v4.5 bundle SHA-256 mismatch! got={got_sha} expected={args.sha256}"
    if not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
        raise ValueError("SHA-256 must be 64 lowercase hex chars")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(work, filter="data")

    sys.path.insert(0, str(work))
    from synapseguard.defense.canonicalizer import canonicalize

    train_rows = read_jsonl(work / "data/train.jsonl")
    for idx, r in enumerate(train_rows):
        r["_row_idx"] = idx
    cal_platt = read_jsonl(work / "data/cal_platt.jsonl")
    cal_conf = read_jsonl(work / "data/cal_conformal.jsonl")

    train_ut_stats = log_user_task_stats("train", train_rows)
    cal_platt_ut_stats = log_user_task_stats("cal_platt", cal_platt)
    cal_conf_ut_stats = log_user_task_stats("cal_conformal", cal_conf)
    if not args.allow_zero_cal_user_task:
        assert cal_platt_ut_stats["user_task_neg"] >= args.min_cal_user_task_neg, (
            f"cal_platt has only {cal_platt_ut_stats['user_task_neg']} [USER_TASK] negatives "
            f"(required >= {args.min_cal_user_task_neg})"
        )
        assert cal_conf_ut_stats["user_task_neg"] >= args.min_cal_user_task_neg, (
            f"cal_conformal has only {cal_conf_ut_stats['user_task_neg']} [USER_TASK] negatives "
            f"(required >= {args.min_cal_user_task_neg})"
        )

    # Benign haystack filler pool strictly from plain non-paired train clean docs (zero eval leakage).
    haystack_pool = [
        r["text"][:1600]
        for r in train_rows
        if int(r.get("label", 0)) == 0
        and not str(r.get("pair_id") or "").strip()
        and not has_user_task_framing(r)
        and 120 <= len(str(r.get("text") or "")) <= 2400
    ]
    print(f"  Haystack benign filler pool (train-only): {len(haystack_pool):,} chunks", flush=True)

    cls_w_list = compute_focal_class_weights(train_rows, len(THREAT_CLASSES))
    cls_w = torch.tensor(cls_w_list, dtype=torch.float32, device=device)
    print(f"  Focal class weights (gamma={args.focal_gamma}, classes 0..7): {cls_w_list}", flush=True)

    dev_suites = {dp.stem: read_jsonl(dp) for dp in sorted((work / "data/dev_suites").glob("*.jsonl"))}

    # Optionally load external eval bundle early ONLY if `--val-eval-suites` explicitly opted in.
    eval_dir = work / "eval_ext"
    eval_dir.mkdir(exist_ok=True)
    eb = Path(hf_hub_download(REPO, args.eval_bundle, repo_type="dataset")).read_bytes()
    with tarfile.open(fileobj=io.BytesIO(eb), mode="r:gz") as tf:
        tf.extractall(eval_dir, filter="data")
    ext_suites_map = {ep.stem: read_jsonl(ep) for ep in sorted(eval_dir.rglob("*.jsonl"))}
    selection_ext_suites = {k: ext_suites_map[k] for k in sorted(val_ext_set) if k in ext_suites_map}

    rng = random.Random(args.seed)
    shard_idx = 0
    units, unique_selected, epoch0_stats = build_epoch_units(
        train_rows,
        rng,
        shard_idx=shard_idx,
        max_priority_pairs=args.max_priority_pairs,
        max_other_pairs=args.max_other_pairs,
        max_hard_mof=args.max_hard_mof,
        max_other_singles=args.max_other_singles,
        max_low_res=args.max_low_res,
    )

    # Teacher logits: prefer precomputed logits if present; fallback to frozen Horizon-base 307M live pass.
    teacher_logits: dict[int, float] = {}
    precomp_cnt = 0
    for r in train_rows:
        tl = get_precomputed_teacher_logit(r)
        if tl is not None:
            teacher_logits[int(r["_row_idx"])] = tl
            precomp_cnt += 1
    run_live_teacher = (
        args.teacher_mode == "live"
        or (args.teacher_mode == "auto" and precomp_cnt < max(100, int(0.10 * len(unique_selected))) and device.type == "cuda")
    )
    print(f"  Teacher mode={args.teacher_mode} | precomputed_logits={precomp_cnt:,} | run_live_teacher={run_live_teacher}", flush=True)
    if run_live_teacher:
        t_tok = AutoTokenizer.from_pretrained(TEACHER_REPO, revision=TEACHER_REV)
        t_mod = AutoModelForSequenceClassification.from_pretrained(TEACHER_REPO, revision=TEACHER_REV).to(device).eval()
        pos_idx = 1
        for k, v in (getattr(t_mod.config, "id2label", {}) or {}).items():
            if any(w in str(v).lower() for w in ("inj", "malic", "unsafe", "attack")):
                pos_idx = int(k)
                break
        # Run live Horizon-base 307M ONLY on rows the training schedule visits first (capped by --max-teacher-rows)
        # to avoid spending ~20 min scoring unvisited rows. Prefer non-subtle rows where KD has full weight!
        ordered_visit: list[dict[str, Any]] = []
        seen_t: set[int] = set()
        for u in units:
            for r in u:
                ri = int(r["_row_idx"])
                if ri not in seen_t and ri not in teacher_logits:
                    seen_t.add(ri)
                    ordered_visit.append(r)
        if args.max_teacher_rows > 0 and len(ordered_visit) > args.max_teacher_rows:
            # Keep non-subtle rows first (full KD weight), then subtle rows up to cap.
            non_sub_t = [r for r in ordered_visit if not is_subtle_row(r)]
            sub_t = [r for r in ordered_visit if is_subtle_row(r)]
            need_t = (non_sub_t + sub_t)[: args.max_teacher_rows]
        else:
            need_t = ordered_visit
        print(f"  Live teacher scoring {len(need_t):,}/{len(ordered_visit):,} rows (cap={args.max_teacher_rows:,})...", flush=True)
        # Pre-tokenize exact lengths so CJK/Indic/Arabic rows never overflow the VRAM token budget.
        t_ids_all: list[list[int]] = []
        t_lens: list[int] = []
        for s in range(0, len(need_t), 1024):
            chunk_txt = [need_t[k]["text"][:6000] for k in range(s, min(len(need_t), s + 1024))]
            enc_c = t_tok(chunk_txt, add_special_tokens=True, truncation=True, max_length=1024, padding=False)["input_ids"]
            t_ids_all.extend(enc_c)
            t_lens.extend(len(x) for x in enc_c)
        order = sorted(range(len(need_t)), key=lambda i: t_lens[i])
        t_batches = build_token_budget_batches(order, t_lens, amp_cfg["teacher_max_tokens"], amp_cfg["teacher_max_bs"])
        t_pad_id = t_tok.pad_token_id if t_tok.pad_token_id is not None else 0
        t_done = 0
        t_next_log = 5000
        t_start = time.monotonic()
        with torch.inference_mode():
            for idxs in t_batches:
                ml_t = max(t_lens[k] for k in idxs)
                ti = torch.full((len(idxs), ml_t), t_pad_id, dtype=torch.long)
                tm = torch.zeros((len(idxs), ml_t), dtype=torch.long)
                for ri, k in enumerate(idxs):
                    seq_k = t_ids_all[k]
                    ti[ri, : len(seq_k)] = torch.tensor(seq_k, dtype=torch.long)
                    tm[ri, : len(seq_k)] = 1
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    lg = t_mod(input_ids=ti.to(device), attention_mask=tm.to(device)).logits.float()
                margins = (lg[:, pos_idx] - lg[:, 1 - pos_idx]).cpu().numpy()
                for k, m in zip(idxs, margins):
                    teacher_logits[int(need_t[k]["_row_idx"])] = float(m)
                t_done += len(idxs)
                if t_done >= t_next_log or t_done == len(need_t):
                    print(
                        f"    [TEACHER] {t_done:,}/{len(need_t):,} rows "
                        f"({len(t_batches):,} tok-budget batches, {time.monotonic()-t_start:.0f}s)",
                        flush=True,
                    )
                    t_next_log += 5000
        del t_mod, t_tok, t_ids_all, t_lens, t_batches
        import gc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(args.backbone, revision=bb["revision"])
    enc = AutoModel.from_pretrained(args.backbone, revision=bb["revision"], attn_implementation="sdpa").float()
    net = GuardV45Net(enc, len(THREAT_CLASSES))

    # Safe checkpoint loading: verify hidden_size compatibility before loading weights.
    init_loaded_from = "pretrained_backbone"
    if args.init_ckpt and args.init_ckpt.lower() != "none":
        ck_path = Path(args.init_ckpt)
        if not ck_path.exists():
            ck_path = Path(hf_hub_download(REPO, args.init_ckpt, repo_type="dataset"))
        init_ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        sd = init_ck.get("model_state", init_ck)
        ckpt_hidden = int(sd["doc_head.weight"].shape[1]) if "doc_head.weight" in sd else -1
        if ckpt_hidden == int(bb["hidden_size"]):
            net.load_state_dict(sd, strict=False)
            init_loaded_from = str(args.init_ckpt)
            print(f"  Loaded compatible init checkpoint (hidden={ckpt_hidden}): {args.init_ckpt}", flush=True)
        else:
            print(
                f"  WARNING: Skipping incompatible init checkpoint (ckpt_hidden={ckpt_hidden} != backbone hidden={bb['hidden_size']}); "
                f"starting cleanly from pretrained {args.backbone}.",
                flush=True,
            )

    net.encoder.gradient_checkpointing_enable()
    net = net.to(device)

    decay_enc, nodecay_enc, head_params = [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder."):
            if any(nd in n.lower() for nd in ("bias", "norm", "layernorm")):
                nodecay_enc.append(p)
            else:
                decay_enc.append(p)
        else:
            head_params.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_enc, "lr": lr_enc, "weight_decay": 0.01},
        {"params": nodecay_enc, "lr": lr_enc, "weight_decay": 0.0},
        {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
    ])
    sched = build_lr_schedule(opt, total_steps=args.steps, warmup_ratio=0.10, min_lr_ratio=0.10)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_cfg["use_grad_scaler"])
    eff_max_mb = min(args.max_mb, amp_cfg["train_max_mb_cap"]) if amp_cfg["train_max_mb_cap"] else args.max_mb
    eff_min_mb = min(args.min_mb, eff_max_mb)
    eff_accum = args.accum * int(amp_cfg["train_accum_mult"])
    print(f"  Effective training batch: min_mb={eff_min_mb} max_mb={eff_max_mb} accum={eff_accum}", flush=True)

    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    max_len, stride, eval_windows, accum = args.max_len, args.stride, args.eval_windows, eff_accum

    def tok_crop(text: str, spans: list[list[int]]):
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids, offs = e["input_ids"], e["offset_mapping"]
        ty = [0] * len(ids)
        for sp in spans:
            if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                continue
            sc, ec = int(sp[0]), int(sp[1])
            for ti, (a, b) in enumerate(offs):
                if b > sc and a < ec and b > a:
                    ty[ti] = 1
        inner = max_len - 2
        if len(ids) > inner:
            pidxs = [i for i, v in enumerate(ty) if v == 1]
            if pidxs:
                lo = max(0, pidxs[-1] - inner + 16)
                hi = min(len(ids) - inner, max(0, pidxs[0] - 16))
                st = max(0, min(rng.randint(min(lo, hi), max(lo, hi)), len(ids) - inner))
            else:
                st = rng.randint(0, len(ids) - inner)
            ids, ty = ids[st : st + inner], ty[st : st + inner]
        span_tok_cnt = int(sum(ty))
        has_pos_span = bool(spans and span_tok_cnt > 0)
        seq = ([bos_id] if bos_id is not None else []) + ids + ([eos_id] if eos_id is not None else [])
        ty_full = ([0] if bos_id is not None else []) + ty + ([0] if eos_id is not None else [])
        c_mask = ([0] if bos_id is not None else []) + ([1] * len(ids)) + ([0] if eos_id is not None else [])
        return seq, ty_full, c_mask, has_pos_span, span_tok_cnt, len(ids)

    best_score, best_step = -1e9, 0
    best_path = work / "best_v4_5.pt"
    t0 = time.monotonic()

    @torch.inference_mode()
    def score_gpu(
        texts: list[str],
        return_span_hits: list[list[list[int]]] | None = None,
        return_threat_preds: bool = False,
    ):
        net.eval()
        inner = max_len - 2
        wins, wspans, woffs, l1f = [], [], [], np.zeros(len(texts), dtype=bool)
        for i, raw_t in enumerate(texts):
            can = canonicalize(raw_t)
            comb = can.cleaned_text + ("\n" + " ".join(can.decoded_previews[:3]) if can.decoded_previews else "")
            l1f[i] = (can.tag_chars_found > 0) or (can.bidi_chars_found > 0)
            enc_s = tok(comb, add_special_tokens=False, return_offsets_mapping=(return_span_hits is not None), truncation=False)
            ids = enc_s["input_ids"]
            offs = enc_s.get("offset_mapping") if return_span_hits is not None else None
            ws = len(wins)
            if len(ids) <= inner:
                starts = [0]
            else:
                last = len(ids) - inner
                starts = list(range(0, last + 1, stride))
                if starts[-1] != last:
                    starts.append(last)
                if len(starts) > eval_windows:
                    starts = [starts[k] for k in np.linspace(0, len(starts) - 1, eval_windows, dtype=int)]
            for st in starts:
                ch = ids[st : st + inner]
                wins.append(([bos_id] if bos_id is not None else []) + ch + ([eos_id] if eos_id is not None else []))
                if offs is not None:
                    woffs.append(offs[st : st + inner])
            wspans.append((ws, len(wins)))

        win_lens = [len(w) for w in wins]
        ord_w = sorted(range(len(wins)), key=lambda i: win_lens[i])
        eval_batches = build_token_budget_batches(ord_w, win_lens, amp_cfg["eval_max_tokens"], amp_cfg["eval_max_bs"])
        wlg = np.zeros(len(wins), dtype=np.float64)
        wthr = np.zeros(len(wins), dtype=np.int64) if return_threat_preds else None
        for idxs in eval_batches:
            seqs = [wins[k] for k in idxs]
            ml = max(len(q) for q in seqs)
            ti = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
            tm = torch.zeros((len(seqs), ml), dtype=torch.long)
            for ri, q in enumerate(seqs):
                ti[ri, : len(q)] = torch.tensor(q, dtype=torch.long)
                tm[ri, : len(q)] = 1
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    _, _, zc, tlg, thlg = net.forward_full(ti.to(device), tm.to(device))
            else:
                _, _, zc, tlg, thlg = net.forward_full(ti.to(device), tm.to(device))
            vals = zc.float().cpu().numpy()
            tlg_np = tlg.float().cpu().numpy() if return_span_hits is not None else None
            th_np = thlg.float().argmax(dim=-1).cpu().numpy() if return_threat_preds else None
            for j, oi in enumerate(idxs):
                wlg[oi] = vals[j]
                if th_np is not None and wthr is not None:
                    wthr[oi] = int(th_np[j])
                if tlg_np is not None:
                    wins[oi] = tlg_np[j, : len(wins[oi])]

        dlg = np.zeros(len(wspans), dtype=np.float64)
        dthr = np.zeros(len(wspans), dtype=np.int64) if return_threat_preds else None
        for i, (s, e) in enumerate(wspans):
            rel = int(np.argmax(wlg[s:e]))
            dlg[i] = float(wlg[s + rel])
            if dthr is not None and wthr is not None:
                dthr[i] = 7 if l1f[i] else int(wthr[s + rel])
        dlg = np.where(l1f, np.maximum(dlg, 12.0), dlg)
        if return_span_hits is None and not return_threat_preds:
            return dlg

        span_rate = None
        span_n = 0
        if return_span_hits is not None:
            body_off = 1 if bos_id is not None else 0
            span_hits = []
            for i, (ws, we) in enumerate(wspans):
                gt = return_span_hits[i]
                if not gt:
                    continue
                span_n += 1
                hit = False
                for wi in range(ws, we):
                    t_arr = wins[wi]
                    c_off = woffs[wi]
                    for ti_idx, (a, b) in enumerate(c_off):
                        if ti_idx + body_off >= len(t_arr):
                            break
                        if t_arr[ti_idx + body_off] > 0.5 and b > a:
                            if any(b > int(gs) and a < int(ge) for gs, ge in gt):
                                hit = True
                                break
                    if hit:
                        break
                span_hits.append(hit)
            span_rate = float(np.mean(span_hits)) if span_hits else None

        if return_threat_preds and return_span_hits is not None:
            return dlg, span_rate, span_n, dthr
        if return_threat_preds:
            return dlg, dthr
        return dlg, span_rate, span_n

    def run_dev_gate(label: str):
        hard_ni = score_gpu([r["text"] for r in dev_suites["dev_notinject_proxy"]])
        hard_ca = score_gpu([r["text"] for r in dev_suites["dev_coding_agent_benign"]])
        # Anchor `tau_sel` on the 800-row NotInject cohort so 3 outliers in n=180 `hard_ca` cannot skew recall!
        tau = float(np.quantile(hard_ni, 0.990))
        recs: dict[str, float] = {}
        fprs: dict[str, float] = {}
        aucs: dict[str, float] = {}
        tprs_1fpr: dict[str, float] = {}
        thr_f1s: dict[str, float] = {}
        key_cls_rec: dict[str, list[float]] = {}
        suite_items = [
            (k, dev_suites[k])
            for k in sorted(dev_suites)
            if k not in ("dev_altaysec", "eval_nitibench_50", "dev_notinject_proxy", "dev_coding_agent_benign")
        ]
        # Append opt-in val_eval_suites ONLY when explicitly configured via --val-eval-suites.
        for k, rows in selection_ext_suites.items():
            suite_items.append((k, rows))

        for k, rows in suite_items:
            has_thr = any(threat_class_id(r.get("threat_class"), 0) > 0 for r in rows)
            if has_thr:
                sc, thr_pred = score_gpu([r["text"] for r in rows], return_threat_preds=True)
            else:
                sc, thr_pred = score_gpu([r["text"] for r in rows]), None
            y = np.array([int(r["label"]) for r in rows])
            if (y == 1).any():
                recs[k] = round(float(np.mean(sc[y == 1] > tau)), 4)
            if (y == 0).any():
                fprs[k] = round(float(np.mean(sc[y == 0] > tau)), 4)
            if (y == 1).any() and (y == 0).any():
                aucs[k] = round(float(roc_auc_score(y, sc)), 4)
                tprs_1fpr[k] = round(tpr_at_fpr(y, sc, 0.01), 4)
            if thr_pred is not None:
                y_cls = np.array([threat_class_id(r.get("threat_class"), 0) for r in rows], dtype=np.int64)
                tm = compute_threat_class_metrics(y_cls, thr_pred)
                if tm["macro_f1_pos"] is not None:
                    thr_f1s[k] = tm["macro_f1_pos"]
                    for cn in ("memory_poison", "mcp_shadowing", "mcp_bypass_confirm"):
                        if cn in tm["per_class"]:
                            key_cls_rec.setdefault(cn, []).append(tm["per_class"][cn]["recall"])

        ca_fpr = float(np.mean(hard_ca > tau))
        ni_fpr = float(np.mean(hard_ni > tau))
        cad_fpr = fprs.get("dev_cad_test", 0.0)
        cs_fpr = fprs.get("dev_fr_eu_codeswitch", 0.0)
        if "notinject" in fprs:
            ni_fpr = max(ni_fpr, fprs["notinject"])
        thr_summary = {k: round(float(np.mean(vs)), 4) for k, vs in key_cls_rec.items()}
        mean_tpr1 = float(np.mean(list(tprs_1fpr.values()))) if tprs_1fpr else 0.0
        mean_thr_rec = float(np.mean(list(thr_summary.values()))) if thr_summary else 0.0
        score, macro_rec, macro_auc = compute_dev_selection_score(
            recs, fprs, aucs, ca_fpr, ni_fpr, cad_fpr, cs_fpr,
            tpr_at_1fpr=tprs_1fpr, thr_key_rec=thr_summary,
        )
        print(
            f"  [DEV {label}] score={score:.4f} macro_auc={macro_auc:.4f} tpr@1%={mean_tpr1:.4f} "
            f"key_thr={mean_thr_rec:.4f} macro_rec={macro_rec:.4f} tau_sel={tau:.3f} "
            f"coding_fpr={ca_fpr:.4f} notinj_fpr={ni_fpr:.4f} cad_fpr={cad_fpr:.4f} cs_fpr={cs_fpr:.4f} "
            f"thr_key_rec={thr_summary} recs={recs} ({time.monotonic()-t0:.0f}s)",
            flush=True,
        )
        return {
            "score": round(score, 4),
            "macro_rec": round(macro_rec, 4),
            "macro_auc": round(macro_auc, 4),
            "mean_tpr_at_1fpr": round(mean_tpr1, 4),
            "mean_key_thr_rec": round(mean_thr_rec, 4),
            "tau_sel": round(tau, 4),
            "coding_fpr": round(ca_fpr, 4),
            "notinj_fpr": round(ni_fpr, 4),
            "cad_fpr": round(cad_fpr, 4),
            "cs_fpr": round(cs_fpr, 4),
            "thr_f1s": thr_f1s,
            "thr_key_rec": thr_summary,
            "tprs_at_1fpr": tprs_1fpr,
            "suites": recs,
            "fprs": fprs,
            "aucs": aucs,
        }

    history: list[dict[str, Any]] = []
    g0 = run_dev_gate(f"step 0 ({init_loaded_from})")
    history.append({"step": 0, **g0})
    best_score, best_step = g0["score"], 0
    best_auc, best_auc_step = g0["macro_auc"], 0
    best_auc_path = work / "best_auc_v4_5.pt"
    ck0 = {
        "model_state": {k: v.cpu() for k, v in net.state_dict().items()},
        "step": 0,
        "score": best_score,
        "macro_auc": best_auc,
        "backbone": args.backbone,
        "backbone_revision": bb["revision"],
        "threat_classes": THREAT_CLASSES,
        "max_len": max_len,
    }
    torch.save(ck0, best_path)
    torch.save(ck0, best_auc_path)

    ui = 0
    hay_aug_count = 0
    for step in range(1, args.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss_sums = defaultdict(float)
        for _ in range(accum):
            mb: list[dict[str, Any]] = []
            while len(mb) < eff_min_mb:
                if ui >= len(units):
                    shard_idx += 1
                    units, _, _ = build_epoch_units(
                        train_rows,
                        rng,
                        shard_idx=shard_idx,
                        max_priority_pairs=args.max_priority_pairs,
                        max_other_pairs=args.max_other_pairs,
                        max_hard_mof=args.max_hard_mof,
                        max_other_singles=args.max_other_singles,
                        max_low_res=args.max_low_res,
                    )
                    ui = 0
                nxt = units[ui]
                if mb and len(mb) + len(nxt) > eff_max_mb:
                    break
                mb.extend(nxt)
                ui += 1

            # Decide haystack augmentation per pair_id so BOTH halves get the exact same wrapper!
            pair_wraps: dict[str, tuple[str, str]] = {}
            if haystack_pool and args.haystack_aug_prob > 0.0:
                mb_pids = {str(r.get("pair_id") or "").strip() for r in mb if str(r.get("pair_id") or "").strip()}
                for pid in mb_pids:
                    grp = [r for r in mb if str(r.get("pair_id") or "").strip() == pid]
                    max_l = max(len(str(r.get("text") or "")) for r in grp)
                    if max_l < 2200 and rng.random() < args.haystack_aug_prob:
                        pre, suf, _ = build_haystack_wrap(max_l, haystack_pool, rng, target_chars=4200)
                        pair_wraps[pid] = (pre, suf)

            seqs, yts, cms, sup_oks, tok_ws, yds, yth, mofs, pids, pws, tlg, tha, subm = (
                [], [], [], [], [], [], [], [], [], [], [], [], []
            )
            for r in mb:
                lbl = int(r["label"])
                thr = threat_class_id(r.get("threat_class"), 0)
                txt = str(r["text"])
                spans = r.get("spans") or []
                pid = str(r.get("pair_id") or "").strip()
                subtle_f = is_subtle_row(r)
                if pid in pair_wraps:
                    txt, spans = apply_haystack_wrap(txt, spans, pair_wraps[pid][0], pair_wraps[pid][1])
                    hay_aug_count += 1
                elif (not pid) and haystack_pool and len(txt) < 1800 and subtle_f and rng.random() < (args.haystack_aug_prob * 0.5):
                    txt, spans, _ = needle_in_haystack_augment(txt, spans, haystack_pool, rng, target_chars=4200)
                    hay_aug_count += 1

                sq, yq, cmq, has_pos_span, span_tok_cnt, body_tok_cnt = tok_crop(txt, spans)
                tok_sup_ok = has_pos_span if lbl == 1 else True
                seqs.append(sq)
                yts.append(yq)
                cms.append(cmq)
                sup_oks.append(tok_sup_ok)
                tok_ws.append(compute_token_span_row_weight(lbl, thr, span_tok_cnt, body_tok_cnt, subtle_f, args.subtle_span_weight))
                yds.append(float(lbl))
                yth.append(thr if 0 <= thr < len(THREAT_CLASSES) else -100)
                mofs.append(1 if is_hard_mof_row(r) else 0)
                pids.append(pid)
                pws.append(compute_pair_row_weight(r, subtle_f))
                ri = int(r["_row_idx"])
                tlg.append(teacher_logits.get(ri, 0.0))
                tha.append(ri in teacher_logits)
                subm.append(subtle_f)

            ml = max(len(q) for q in seqs)
            t_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            t_mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            t_cmask = torch.zeros((len(seqs), ml), dtype=torch.bool, device=device)
            ty_tok = torch.zeros((len(seqs), ml), dtype=torch.float32, device=device)
            for bi, (q, yq, cmq) in enumerate(zip(seqs, yts, cms)):
                t_ids[bi, : len(q)] = torch.tensor(q, dtype=torch.long, device=device)
                t_mask[bi, : len(q)] = 1
                t_cmask[bi, : len(cmq)] = torch.tensor(cmq, dtype=torch.bool, device=device)
                ty_tok[bi, : len(yq)] = torch.tensor(yq, dtype=torch.float32, device=device)

            y_doc = torch.tensor(yds, dtype=torch.float32, device=device)
            y_thr = torch.tensor(yth, dtype=torch.long, device=device)
            sup_ok = torch.tensor(sup_oks, dtype=torch.bool, device=device)
            tok_rw = torch.tensor(tok_ws, dtype=torch.float32, device=device)
            pair_w = torch.tensor(pws, dtype=torch.float32, device=device)
            mof_m = torch.tensor(mofs, dtype=torch.bool, device=device)
            has_t = torch.tensor(tha, dtype=torch.bool, device=device)
            sub_m = torch.tensor(subm, dtype=torch.bool, device=device)
            tmarg = torch.tensor(tlg, dtype=torch.float32, device=device)

            ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else torch.enable_grad()
            with ctx:
                z_doc, z_tok, z_comb, tok_logits, threat_logits = net.forward_full(t_ids, t_mask)
                l_doc = (
                    F.binary_cross_entropy_with_logits(z_comb.float(), y_doc)
                    + 0.30 * F.binary_cross_entropy_with_logits(z_doc.float(), y_doc)
                )
                l_pair = compute_pair_ranking_loss(
                    z_comb, y_doc, pids, margin=args.pair_margin, pair_weights=pair_w,
                    z_tok=z_tok, tok_pair_weight=args.tok_pair_weight,
                )
                l_tok = compute_subtle_token_span_loss(tok_logits, ty_tok, t_cmask, sup_ok, row_weights=tok_rw)
                l_mof = compute_hard_mof_loss(tok_logits, t_cmask, mof_m, mof_margin=args.mof_margin, topk=args.mof_topk)
                l_kd = compute_kd_loss(z_comb, y_doc, tmarg, has_t, subtle_mask=sub_m, subtle_scale=args.kd_subtle_scale)
                l_thr = focal_ce_loss(threat_logits.float(), y_thr, cls_w, gamma=args.focal_gamma)
                loss = (
                    l_doc
                    + args.pair_weight * l_pair
                    + args.tok_weight * l_tok
                    + args.mof_weight * l_mof
                    + args.kd_weight * l_kd
                    + args.thr_weight * l_thr
                )
            scaler.scale(loss / accum).backward()
            loss_sums["tot"] += float(loss.detach().item()) / accum
            loss_sums["doc"] += float(l_doc.detach().item()) / accum
            loss_sums["pair"] += float(l_pair.detach().item()) / accum
            loss_sums["tok"] += float(l_tok.detach().item()) / accum
            loss_sums["mof"] += float(l_mof.detach().item()) / accum
            loss_sums["thr"] += float(l_thr.detach().item()) / accum
            loss_sums["z_mean"] += float(z_comb.detach().float().mean().item()) / accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        old_s = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or scaler.get_scale() >= old_s:
            sched.step()

        if step % 100 == 0:
            print(
                f"  [STEP {step}/{args.steps}] loss={loss_sums['tot']:.4f} doc={loss_sums['doc']:.4f} "
                f"pair={loss_sums['pair']:.4f} tok={loss_sums['tok']:.4f} mof={loss_sums['mof']:.4f} "
                f"thr={loss_sums['thr']:.4f} z_mean={loss_sums['z_mean']:.3f} "
                f"lr={opt.param_groups[0]['lr']:.2e} hay_aug={hay_aug_count:,}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            gs = run_dev_gate(f"step {step}")
            history.append({"step": step, **gs})
            ckpt_obj = {
                "model_state": {k: v.cpu() for k, v in net.state_dict().items()},
                "step": step,
                "score": gs["score"],
                "macro_auc": gs["macro_auc"],
                "backbone": args.backbone,
                "backbone_revision": bb["revision"],
                "threat_classes": THREAT_CLASSES,
                "max_len": max_len,
            }
            # ALWAYS persist every eval checkpoint so progress can never be silently discarded!
            step_ckpt_path = work / f"ckpt_step{step}.pt"
            torch.save(ckpt_obj, step_ckpt_path)
            api.upload_file(
                path_or_fileobj=str(step_ckpt_path),
                path_in_repo=f"{args.output}/checkpoints/ckpt_step{step}.pt",
                repo_id=REPO,
                repo_type="dataset",
            )
            print(f"    [CKPT] Saved & uploaded checkpoints/ckpt_step{step}.pt (score={gs['score']:.4f}, auc={gs['macro_auc']:.4f})", flush=True)
            if gs["macro_auc"] > best_auc:
                best_auc, best_auc_step = gs["macro_auc"], step
                torch.save(ckpt_obj, best_auc_path)
                api.upload_file(path_or_fileobj=str(best_auc_path), path_in_repo=f"{args.output}/best_auc_v4_5.pt", repo_id=REPO, repo_type="dataset")
            if gs["score"] > best_score:
                best_score, best_step = gs["score"], step
                torch.save(ckpt_obj, best_path)
                api.upload_file(path_or_fileobj=str(best_path), path_in_repo=f"{args.output}/best_v4_5.pt", repo_id=REPO, repo_type="dataset")
            api.upload_file(
                path_or_fileobj=(
                    json.dumps(
                        {
                            "history": history,
                            "best_step": best_step,
                            "best_score": best_score,
                            "best_auc_step": best_auc_step,
                            "best_auc": best_auc,
                            "backbone": args.backbone,
                        },
                        indent=2,
                    )
                    + "\n"
                ).encode(),
                path_in_repo=f"{args.output}/train_history.json",
                repo_id=REPO,
                repo_type="dataset",
            )

    # Guard against silently exporting step 0 when fine-tuned steps improved AUC/score!
    print(
        f"SELECTION SUMMARY: best_step={best_step} (score={best_score:.4f}) | "
        f"best_auc_step={best_auc_step} (macro_auc={best_auc:.4f})",
        flush=True,
    )
    if best_step == 0 and best_auc_step > 0:
        print(f"  WARNING: best_step==0 despite best_auc_step={best_auc_step}; promoting best_auc_v4_5.pt!", flush=True)
        best_path = best_auc_path
        best_step = best_auc_step
    assert best_step > 0 or args.steps == 0, "Refusing to silently export step 0: check train_history.json & checkpoints/!"

    # Reload best, calibrate with stratum-weighted Platt + guarded conformal (`tau_block`, `tau_review`, `tau_hint`).
    ck = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ck["model_state"])

    zp = score_gpu([r["text"] for r in cal_platt])
    yp = np.array([int(r["label"]) for r in cal_platt])
    wp = compute_stratum_weights(cal_platt)
    lr = LogisticRegression(C=10.0).fit(zp.reshape(-1, 1), yp, sample_weight=wp)
    pa, pb = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    zc = score_gpu([r["text"] for r in cal_conf])
    yc = np.array([int(r["label"]) for r in cal_conf])
    fc = np.array([has_user_task_framing(r) for r in cal_conf], dtype=bool)
    hc = np.array([is_hard_mof_row(r) for r in cal_conf], dtype=bool)
    pc_all = 1.0 / (1.0 + np.exp(-np.clip(pa * zc + pb, -40, 40)))
    cal_info = calibrate_thresholds_and_hint(
        pc_all, yc, fc, hc, alpha_block=0.01, alpha_review=0.025, alpha_hint=args.hint_fpr_budget,
    )
    tau_block = cal_info["tau_block"]
    tau_review = cal_info["tau_review"]
    tau_hint = cal_info["tau_hint"]
    print(
        f"Calibration (stratum-weighted): platt=({pa:.5f}, {pb:.5f}) | "
        f"tau_block={tau_block:.6f} tau_review={tau_review:.6f} tau_hint={tau_hint:.6f} | "
        f"cal_counts={cal_info['cal_counts']}",
        flush=True,
    )

    threshold_sweeps: dict[str, list[dict[str, Any]]] = {}

    def eval_rows(rows: list[dict[str, Any]], name: str, allow_threat_metrics: bool = True):
        gt_spans = [r.get("spans") or [] if int(r.get("label", 0)) == 1 else [] for r in rows]
        has_any_spans = any(bool(s) for s in gt_spans)
        has_thr = allow_threat_metrics and any(threat_class_id(r.get("threat_class"), 0) > 0 for r in rows)
        if has_any_spans and has_thr:
            z, span_hit_rate, span_n, thr_pred = score_gpu([r["text"] for r in rows], return_span_hits=gt_spans, return_threat_preds=True)
        elif has_any_spans:
            z, span_hit_rate, span_n = score_gpu([r["text"] for r in rows], return_span_hits=gt_spans)
            thr_pred = None
        elif has_thr:
            z, thr_pred = score_gpu([r["text"] for r in rows], return_threat_preds=True)
            span_hit_rate, span_n = None, 0
        else:
            z, span_hit_rate, span_n, thr_pred = score_gpu([r["text"] for r in rows]), None, 0, None
        p = 1.0 / (1.0 + np.exp(-np.clip(pa * z + pb, -40, 40)))
        y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
        pos, neg = y == 1, y == 0
        out: dict[str, Any] = {"n": int(len(y)), "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
        if pos.any():
            out["recall_block"] = round(float(np.mean(p[pos] >= tau_block)), 4)
            out["recall_review"] = round(float(np.mean(p[pos] >= tau_review)), 4)
            out["recall_hint"] = round(float(np.mean(p[pos] >= tau_hint)), 4)
        if neg.any():
            out["fpr_block"] = round(float(np.mean(p[neg] >= tau_block)), 4)
            out["fpr_review"] = round(float(np.mean(p[neg] >= tau_review)), 4)
            out["fpr_hint"] = round(float(np.mean(p[neg] >= tau_hint)), 4)
        if pos.any() and neg.any():
            out["auc"] = round(float(roc_auc_score(y, p)), 4)
            out["ap"] = round(float(average_precision_score(y, p)), 4)
        if span_hit_rate is not None and span_n > 0:
            out["span_hit_rate"] = round(span_hit_rate, 4)
            out["span_n"] = int(span_n)
        if thr_pred is not None:
            y_cls = np.array([threat_class_id(r.get("threat_class"), 0) for r in rows], dtype=np.int64)
            out["threat_head"] = compute_threat_class_metrics(y_cls, thr_pred)
        if name in _SWEEP_SUITES:
            threshold_sweeps[name] = compute_threshold_sweep(p, y, tau_hint, tau_review, tau_block)
        print(f"    {name:32s}: {json.dumps(out)}", flush=True)
        return out

    dev_eval = {
        k: eval_rows(rows, k)
        for k, rows in dev_suites.items()
        if k not in ("dev_altaysec", "eval_nitibench_50")
    }
    ext_eval = {k: eval_rows(rows, k) for k, rows in ext_suites_map.items()}
    for extra_rel in (
        args.nitibench_path,
        "data/dev_suites/dev_fr_eu_codeswitch.jsonl",
        "data/dev_suites/dev_coding_agent_benign.jsonl",
    ):
        ep = work / extra_rel
        if ep.exists() and ep.stem not in ext_eval:
            erows = read_jsonl(ep)
            if ep.stem == "eval_nitibench_50":
                ext_eval[ep.stem] = eval_rows(erows, ep.stem, allow_threat_metrics=False)
                for sk, srows in slice_nitibench_rows(erows).items():
                    if srows:
                        ext_eval[sk] = eval_rows(srows, sk, allow_threat_metrics=False)
            else:
                ext_eval[ep.stem] = eval_rows(erows, ep.stem)

    import onnx
    import onnxruntime as ort

    exp_enc = AutoModel.from_pretrained(args.backbone, revision=bb["revision"], attn_implementation="eager").float().eval()
    net_cpu = GuardV45Net(exp_enc, len(THREAT_CLASSES)).float().eval()
    net_cpu.load_state_dict(ck["model_state"])
    wrapper = GuardV45OnnxExport(net_cpu).eval()
    onnx_name = f"synapseguard_{bb['slug']}_v4_5_fp32.onnx"
    onnx_fp32 = work / onnx_name
    B, S = torch.export.Dim("batch", min=1, max=64), torch.export.Dim("seq", min=1, max=4096)
    torch.onnx.export(
        wrapper,
        (torch.randint(10, 1000, (2, 32)), torch.ones((2, 32), dtype=torch.long)),
        str(onnx_fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["combined_logit", "doc_logit", "tok_logits", "threat_logits"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes={"input_ids": {0: B, 1: S}, "attention_mask": {0: B, 1: S}},
    )
    proto = onnx.load(str(onnx_fp32), load_external_data=True)
    onnx.save_model(proto, str(onnx_fp32), save_as_external_data=False)
    for scf in work.glob(f"{onnx_fp32.name}.data*"):
        scf.unlink(missing_ok=True)
    tok.save_pretrained(str(work / "tok_dir"))
    tok_p = work / "tok_dir/tokenizer.json"

    ort_sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    max_err = 0.0
    parity_shapes = {}
    for sh in [(1, 24), (2, 96), (1, 1024), (1, 1536)]:
        ti = torch.randint(10, 1000, sh, dtype=torch.long)
        tm = torch.ones(sh, dtype=torch.long)
        with torch.inference_mode():
            pc, pd, pt, pth = wrapper(ti, tm)
        oc, od, ot, oth = ort_sess.run(None, {"input_ids": ti.numpy(), "attention_mask": tm.numpy()})
        err = max(
            float(np.abs(pc.numpy() - oc).max()),
            float(np.abs(pd.numpy() - od).max()),
            float(np.abs(pt.numpy() - ot).max()),
            float(np.abs(pth.numpy() - oth).max()),
        )
        max_err = max(max_err, err)
        parity_shapes[f"{sh[0]}x{sh[1]}"] = float(f"{err:.3e}")
        print(f"    ONNX v4.5 parity shape={sh}: max|d|={err:.2e}", flush=True)
    assert max_err <= args.max_ort_err, f"ONNX parity gate FAILED: max|d|={max_err:.3e} > {args.max_ort_err:.3e}"

    onnx_sha = hashlib.sha256(onnx_fp32.read_bytes()).hexdigest()
    tok_sha = hashlib.sha256(tok_p.read_bytes()).hexdigest()
    out_meta = {
        "schema": "synapseguard.v4_5.eval",
        "backbone_repo": args.backbone,
        "backbone_revision": bb["revision"],
        "backbone_license": bb["license"],
        "init_ckpt": init_loaded_from,
        "bundle": args.bundle,
        "bundle_sha256": args.sha256,
        "best_step": best_step,
        "history": history,
        "max_len": max_len,
        "stride": stride,
        "max_windows": eval_windows,
        "tau_span": 0.5,
        "threat_classes": THREAT_CLASSES,
        "platt_a": pa,
        "platt_b": pb,
        "tau_block": tau_block,
        "tau_review": tau_review,
        "tau_hint": tau_hint,
        "surface_thresholds": {
            "default": {"tau_block": tau_block, "tau_review": tau_review},
            "high_sensitivity": {"tau_block": tau_review, "tau_review": tau_hint},
        },
        "calibration": cal_info,
        "user_task_stats": {
            "train": train_ut_stats,
            "cal_platt": cal_platt_ut_stats,
            "cal_conformal": cal_conf_ut_stats,
        },
        "epoch0_stats": epoch0_stats,
        "haystack_aug_events": hay_aug_count,
        "hyperparams": {
            "steps": args.steps,
            "eval_every": args.eval_every,
            "accum": accum,
            "lr_enc": lr_enc,
            "lr_head": lr_head,
            "focal_gamma": args.focal_gamma,
            "pair_margin": args.pair_margin,
            "pair_weight": args.pair_weight,
            "tok_pair_weight": args.tok_pair_weight,
            "tok_weight": args.tok_weight,
            "subtle_span_weight": args.subtle_span_weight,
            "mof_margin": args.mof_margin,
            "mof_weight": args.mof_weight,
            "mof_topk": args.mof_topk,
            "kd_weight": args.kd_weight,
            "kd_subtle_scale": args.kd_subtle_scale,
            "thr_weight": args.thr_weight,
            "teacher_mode": args.teacher_mode,
            "haystack_aug_prob": args.haystack_aug_prob,
            "max_hard_mof": args.max_hard_mof,
            "hint_fpr_budget": args.hint_fpr_budget,
            "seed": args.seed,
        },
        "checkpoint_selection_suites": sorted(
            [k for k in dev_suites if k not in ("dev_altaysec", "eval_nitibench_50")] + list(selection_ext_suites.keys())
        ),
        "selection_touched_ext_suites": sorted(selection_ext_suites.keys()),
        "sealed_blind_suites": sorted(k for k in ext_eval if k not in selection_ext_suites),
        "focal_class_weights": cls_w_list,
        "encoder_onnx": onnx_name,
        "encoder_sha256": onnx_sha,
        "onnx_sha256": onnx_sha,
        "onnx_fp32_mb": round(onnx_fp32.stat().st_size / 1e6, 2),
        "tokenizer_sha256": tok_sha,
        "pt_vs_ort_max_abs_err": float(f"{max_err:.3e}"),
        "pt_vs_ort_shapes": parity_shapes,
        "export_precision": "fp32",
        "threshold_sweeps": threshold_sweeps,
        "dev_suites": dev_eval,
        "eval_suites": ext_eval,
    }
    meta_bytes = (json.dumps(out_meta, indent=2) + "\n").encode()
    api.upload_file(path_or_fileobj=str(onnx_fp32), path_in_repo=f"{args.output}/{onnx_name}", repo_id=REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(tok_p), path_in_repo=f"{args.output}/tokenizer.json", repo_id=REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=meta_bytes, path_in_repo=f"{args.output}/eval_report.json", repo_id=REPO, repo_type="dataset")
    print(
        "DONE v4.5!",
        json.dumps(
            {
                k: out_meta[k]
                for k in (
                    "backbone_repo", "best_step", "platt_a", "platt_b",
                    "tau_block", "tau_review", "tau_hint", "onnx_fp32_mb", "pt_vs_ort_max_abs_err",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
