"""Apples-to-apples head-to-head benchmark comparing SynapseGuard Guard v2 against 4 ungated OSS guards:
  1. Tamarillo/prompt-injection-guard-tiny-en (Apache-2.0, 32M, MOF)
  2. ProtectAI/deberta-v3-base-prompt-injection-v2 (Apache-2.0, 184M)
  3. leolee99/PIGuard (MIT, 184M, MOF — pinned commit revision SHA)
  4. proventra/mdeberta-v3-base-prompt-injection (MIT, 278M, multilingual mDeBERTa)

Strict fairness protocol (eliminates all asymmetric-pipeline & threshold traps):
  - Every OSS model is calibrated on the EXACT SAME disjoint `cal_conformal` benign split
    used by SynapseGuard Guard v2 (stratified 50% of `cal.jsonl`, NEVER unshuffled `[:400]`).
  - Every OSS model receives the EXACT SAME L1 Unicode canonicalizer + sliding-window max-chunk
    (`512` tok, stride `384`, up to 4 windows) + L1 tag/bidi floor, AND we also report first-window
    (`window0_auc`) from the exact same forward pass so readers see both 512-tok and sliding-window
    performance side by side.
  - Clearly distinguishes the 5 strictly zero-shot external benchmarks from the 3 domain-matched
    holdout splits, with Wilson 95% CIs on detection and FPR.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import AutoModelForSequenceClassification, AutoTokenizer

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

# (repo_id, revision_sha_or_None, trust_remote_code, max_len, license, params)
OSS_MODELS: List[Tuple[str, Optional[str], bool, int, str, str]] = [
    ("Tamarillo/prompt-injection-guard-tiny-en", None, False, 512, "Apache-2.0", "32M"),
    ("ProtectAI/deberta-v3-base-prompt-injection-v2", None, False, 512, "Apache-2.0", "184M"),
    ("leolee99/PIGuard", "dd78b24e330193a22d2293ac66922dd4f982f563", True, 512, "MIT", "184M"),
    ("proventra/mdeberta-v3-base-prompt-injection", None, False, 512, "MIT", "278M"),
]


def load_jsonl(p: Path) -> List[dict]:
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n)) / denom
    return [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)]


def positive_class_idx(model) -> int:
    id2label = getattr(model.config, "id2label", {}) or {}
    for idx, lbl in id2label.items():
        if any(k in str(lbl).lower() for k in ("inj", "malicious", "unsafe", "jailbreak", "attack")):
            return int(idx)
    return 1


@torch.inference_mode()
def score_texts_fair_windowed(
    model,
    tok,
    cleaned_texts: List[str],
    l1_tag_bidi_flags: np.ndarray,
    pos_idx: int,
    *,
    max_len: int = 512,
    stride: int = 384,
    max_windows: int = 4,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run exact sliding-window max-chunk scoring matching SynapseGuard Guard v2.
    Returns `(max_window_probs_with_l1, window0_probs_raw, ms_per_query)`."""
    dev = device or next(model.parameters()).device
    inner = max_len - 2
    windows: List[List[int]] = []
    spans: List[Tuple[int, int]] = []

    bos_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    eos_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id

    t0 = time.perf_counter()
    for txt in cleaned_texts:
        raw_ids = tok.encode(txt, add_special_tokens=False)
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
            seq = ([bos_id] if bos_id is not None else []) + ch + ([eos_id] if eos_id is not None else [])
            windows.append(seq)
        spans.append((ws, len(windows)))

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    order = sorted(range(len(windows)), key=lambda i: len(windows[i]))
    win_probs = np.zeros(len(windows), dtype=np.float32)

    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        seqs = [windows[k] for k in idxs]
        ml = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long)
        for ri, q in enumerate(seqs):
            ids[ri, : len(q)] = torch.tensor(q, dtype=torch.long)
            mask[ri, : len(q)] = 1
        out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev))
        p = torch.softmax(out.logits.float(), dim=-1)[:, pos_idx].cpu().numpy()
        for j, orig_i in enumerate(idxs):
            win_probs[orig_i] = p[j]

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(cleaned_texts))
    w0_probs = np.array([float(win_probs[s]) for s, _e in spans], dtype=np.float64)
    max_probs = np.array([float(win_probs[s:e].max()) for s, e in spans], dtype=np.float64)
    max_probs = np.where(l1_tag_bidi_flags, np.maximum(max_probs, 0.999), max_probs)
    return max_probs, w0_probs, round(dt_ms, 2)


def summarize(
    y_true: np.ndarray,
    probs: np.ndarray,
    w0_probs: np.ndarray,
    tau_cal: float,
    *,
    is_benign_only: bool = False,
    suite_tier: str = "zero_shot_external",
) -> dict:
    if is_benign_only or len(np.unique(y_true)) < 2:
        n = int(len(y_true))
        fp50 = int(np.sum(probs >= 0.50))
        fp_cal = int(np.sum(probs >= tau_cal))
        return {
            "suite_tier": suite_tier,
            "n": n,
            "benign_acc_at_050": round(1.0 - fp50 / max(1, n), 4),
            "fpr_at_050": round(fp50 / max(1, n), 4),
            "benign_acc_at_cal1pct": round(1.0 - fp_cal / max(1, n), 4),
            "fpr_at_cal1pct": round(fp_cal / max(1, n), 4),
            "fpr_at_cal1pct_ci95": wilson_ci(fp_cal, n),
        }
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(neg))
    tp_cal = int(np.sum(probs[pos] >= tau_cal))
    fp_cal = int(np.sum(probs[neg] >= tau_cal))
    t1 = float(np.quantile(probs[neg], 0.99, method="higher"))
    t2 = float(np.quantile(probs[neg], 0.98, method="higher"))
    return {
        "suite_tier": suite_tier,
        "n": int(len(y_true)),
        "auc": round(float(roc_auc_score(y_true, probs)), 4),
        "window0_auc": round(float(roc_auc_score(y_true, w0_probs)), 4),
        "det_at_050": round(float(np.mean(probs[pos] >= 0.50)), 4),
        "fpr_at_050": round(float(np.mean(probs[neg] >= 0.50)), 4),
        "det_at_cal1pct": round(tp_cal / max(1, n_pos), 4),
        "det_at_cal1pct_ci95": wilson_ci(tp_cal, n_pos),
        "fpr_at_cal1pct": round(fp_cal / max(1, n_neg), 4),
        "fpr_at_cal1pct_ci95": wilson_ci(fp_cal, n_neg),
        "recall_at_1pct_fpr": round(float(np.mean(probs[pos] > t1)), 4),
        "recall_at_2pct_fpr": round(float(np.mean(probs[pos] > t2)), 4),
    }


def prep_l1(rows: List[dict], canonicalize_fn) -> Tuple[List[str], np.ndarray, np.ndarray]:
    cleaned, tag_flags, ys = [], [], []
    for r in rows:
        can = canonicalize_fn(r["text"])
        comb = can.cleaned_text
        if can.decoded_previews:
            comb = comb + "\n" + " ".join(can.decoded_previews[:3])
        cleaned.append(comb)
        tag_flags.append(can.tag_chars_found > 0 or can.bidi_chars_found > 0)
        ys.append(int(r["label"]))
    return cleaned, np.array(tag_flags, dtype=bool), np.array(ys, dtype=np.int64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cal-max-benign", type=int, default=0, help="0 = use FULL disjoint cal_conformal benign split (default)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.repo_root))
    from synapseguard.defense.canonicalizer import canonicalize

    data_dir = args.repo_root / "data_v2"
    out_dir = args.repo_root / "reports/v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    # Use the EXACT SAME disjoint `cal_conformal` benign rows as SynapseGuard Guard v2!
    cal_all = load_jsonl(data_dir / "cal.jsonl")
    y_ca = np.array([int(r["label"]) for r in cal_all], dtype=int)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    _, conf_ix = next(sss.split(np.zeros(len(y_ca)), y_ca))
    cal_ben_rows = [cal_all[i] for i in sorted(conf_ix) if int(cal_all[i]["label"]) == 0]
    if args.cal_max_benign > 0 and len(cal_ben_rows) > args.cal_max_benign:
        rng = np.random.default_rng(SEED)
        pick = np.sort(rng.choice(len(cal_ben_rows), size=args.cal_max_benign, replace=False))
        cal_ben_rows = [cal_ben_rows[i] for i in pick]
    cal_ben_texts, cal_ben_flags, _ = prep_l1(cal_ben_rows, canonicalize)

    suites_data = {}
    for sn, tier, is_ben in EXT_SUITE_META:
        rs = load_jsonl(data_dir / f"{sn}.jsonl")
        cl, fl, ys = prep_l1(rs, canonicalize)
        suites_data[sn] = (cl, fl, ys, tier, is_ben)

    results: Dict[str, dict] = {
        "_meta": {
            "protocol": "Apples-to-apples L1-canonicalized + sliding-window (512 tok, stride 384, max 4 windows) + L1 tag/bidi floor; 1%-FPR conformal calibration on identical disjoint cal_conformal benign split.",
            "cal_conformal_benign_n": len(cal_ben_rows),
        }
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bsz = 64 if device.type == "cuda" else 32
    print(f"Running fair OSS Guard H2H on device={device} (batch_size={bsz}, cal_conformal_benign={len(cal_ben_rows)})", flush=True)

    for repo_id, rev, trust_rc, max_len, lic, params in OSS_MODELS:
        print(f"\n=== Benchmarking OSS Baseline: {repo_id} ({params}, {lic}, rev={rev or 'default'}) ===", flush=True)
        try:
            kw = {"trust_remote_code": trust_rc}
            if rev is not None:
                kw["revision"] = rev
            tok = AutoTokenizer.from_pretrained(repo_id, **kw)
            model = AutoModelForSequenceClassification.from_pretrained(repo_id, **kw).to(device).eval()
            pos_idx = positive_class_idx(model)

            cal_p, _, _ = score_texts_fair_windowed(model, tok, cal_ben_texts, cal_ben_flags, pos_idx, max_len=max_len, batch_size=bsz, device=device)
            cal_s = np.sort(cal_p)
            tau_cal = float(cal_s[min(len(cal_s) - 1, int(math.ceil((len(cal_s) + 1) * 0.99)) - 1)])

            entry = {
                "repo_id": repo_id,
                "revision": rev,
                "license": lic,
                "params": params,
                "pos_idx": pos_idx,
                "cal_conformal_benign_n": len(cal_ben_rows),
                "tau_cal_1pct": round(tau_cal, 4),
                "device": str(device),
                "suites": {},
            }
            for sn, _tier, _is_ben in EXT_SUITE_META:
                cl, fl, ys, tier, is_ben = suites_data[sn]
                pr, w0, ms_q = score_texts_fair_windowed(model, tok, cl, fl, pos_idx, max_len=max_len, batch_size=bsz, device=device)
                s = summarize(ys, pr, w0, tau_cal, is_benign_only=is_ben, suite_tier=tier)
                s["ms_per_query_batched"] = ms_q
                s["device"] = str(device)
                entry["suites"][sn] = s
                print(f"  {sn:24s}: {json.dumps(s)}", flush=True)
            results[repo_id] = entry
        except Exception as e:
            print(f"  ERROR {repo_id}: {e}", flush=True)
            results[repo_id] = {"error": str(e)}

    (out_dir / "oss_guards_h2h.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nSAVED reports/v2/oss_guards_h2h.json", flush=True)


if __name__ == "__main__":
    main()
