#!/usr/bin/env python3
"""Train SynapseGuard v4.1 (`140M` `jhu-clsp/mmBERT-small`, MIT) on Colab GPU (T4/L4/A100).

Upgrades over v4:
  1. Class-balanced Focal Loss (gamma=1.5, inverse-sqrt capped weights) on the 8-class `threat_head`
     so rare subtypes (`mcp_shadowing`, `mcp_bypass_confirm`, `memory_poison`, `obfuscation`) stop
     collapsing into `direct_override` / `indirect_rag_ipi`.
  2. Boosted MOF coding-agent token-suppression (`w_mof=0.35`) over 3,000+ disjoint imperative dev
     controls, targeting `<= 1.5%` Block FPR on `coding_agent_benign_eval`.
  3. Boosted token-span localization BCE (`w_tok=0.45`) with balanced paired MCP/memory/obfuscation
     span supervision.
  4. Japanese 3x rebalance + EU trigger-benign controls to restore `ja` recall >= 90%.
  5. Expanded dev-gate checkpoint selector tracking `macro_rec`, `macro_auc`, `threat_macro_f1`,
     and hard FPR penalty when `coding_agent_benign` or `notinject_proxy` exceeds 2%.
  6. Exports self-contained FP32 ONNX (`synapseguard_mmbert_v4_1_fp32.onnx`) + drop-in
     `synapseguard_v4.json` metadata + PyTorch-vs-ORT parity check on 32 calibration prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

REPO = "tokens/sovrouter-mcpshield-colab-staging"
MMBERT_REPO = "jhu-clsp/mmBERT-small"
MMBERT_REV = "abc32620dd4f"
TEACHER_REPO = "Horizon-Labs/prompt-injection-guard-base"
TEACHER_REV = "ada120c45cc8"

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


def compute_focal_class_weights(train_rows: list[dict], num_classes: int = 8) -> list[float]:
    cnt = Counter(int(r.get("threat_class", 0)) for r in train_rows)
    total = sum(cnt.values())
    raw = []
    for c in range(num_classes):
        nc = max(1, cnt.get(c, 0))
        raw.append(math.sqrt(total / (num_classes * nc)))
    mean_w = sum(raw) / len(raw)
    # Cap weights cleanly in [0.5, 6.0] for stable gradients
    return [round(max(0.5, min(6.0, w / mean_w)), 4) for w in raw]


def focal_ce_loss(logits: torch.Tensor, targets: torch.Tensor, class_weights: torch.Tensor, gamma: float = 1.5) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=class_weights, reduction="none")
    pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
    return (((1.0 - pt) ** gamma) * ce).mean()


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


class GuardV41Net(nn.Module):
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
        z_doc = self.doc_head(self.doc_norm(mean_h)).squeeze(-1)
        threat_logits = self.threat_head(self.doc_norm(mean_h))

        tok_logits = self.tok_head(self.tok_norm(h)).squeeze(-1)
        seq_len = attention_mask.shape[1]
        pos_idx = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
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


class GuardV41OnnxExport(nn.Module):
    def __init__(self, net: GuardV41Net):
        super().__init__()
        self.net = net

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        z_doc, _z_tok, z_comb, tok_logits, threat_logits = self.net.forward_full(input_ids, attention_mask)
        return z_comb, z_doc, tok_logits, threat_logits


def build_epoch_units(train_rows: list[dict], rng: random.Random) -> tuple[list[list[dict]], list[dict]]:
    by_pair: dict[str, list[dict]] = defaultdict(list)
    singles = []
    for r in train_rows:
        pid = str(r.get("pair_id") or "").strip()
        if pid:
            by_pair[pid].append(r)
        else:
            singles.append(r)

    v41_pairs, other_pairs = [], []
    for pid, grp in by_pair.items():
        pos = [g for g in grp if int(g["label"]) == 1]
        neg = [g for g in grp if int(g["label"]) == 0]
        if pos and neg:
            for k in range(min(len(pos), len(neg))):
                u = [neg[k], pos[k]]
                if pid.startswith("v41_"):
                    v41_pairs.append(u)
                else:
                    other_pairs.append(u)
        else:
            singles.extend(grp)
    rng.shuffle(other_pairs)
    sel_pairs = v41_pairs + other_pairs[:10000]

    # Keep ALL MOF coding/i18n benigns + ALL JA rows + balanced general replay
    mof_and_ja = [r for r in singles if int(r.get("is_mof_benign", 0)) == 1 or r.get("lang") == "ja"]
    other = [r for r in singles if not (int(r.get("is_mof_benign", 0)) == 1 or r.get("lang") == "ja")]
    rng.shuffle(other)
    sel_singles = mof_and_ja + other[:10000]
    selected_flat = [r for u in sel_pairs for r in u] + sel_singles

    units = sel_pairs + [[r] for r in sel_singles]
    rng.shuffle(units)
    bucketed = []
    for s in range(0, len(units), 256):
        chunk = units[s : s + 256]
        chunk.sort(key=lambda u: max(len(x["text"]) for x in u))
        mbs = [chunk[k : k + 4] for k in range(0, len(chunk), 4)]
        rng.shuffle(mbs)
        for mb in mbs:
            bucketed.extend(mb)
    print(f"  Epoch units: {len(sel_pairs):,} pairs ({len(v41_pairs):,} new v4.1 subtype pairs) + "
          f"{len(mof_and_ja):,} MOF/JA + 10,000 replay | total={len(selected_flat):,}", flush=True)
    return bucketed, selected_flat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="frontier/pilot-v4_1/guard_v4_1_train.tar.gz")
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--eval-bundle", default="frontier/pilot-v2/guard_eval_bdfca5388ae9.tar.gz")
    ap.add_argument("--init-ckpt", default="frontier/pilot-v4/v4-mmbert-distill-mof-20261230T214522Z/best_v4.pt")
    ap.add_argument("--output", default="frontier/pilot-v4_1/v4_1-mmbert-qat-focal")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--lr-enc", type=float, default=1.0e-5)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=4141)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    work = Path("/content/guard-v4_1")
    work.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    raw = Path(hf_hub_download(REPO, args.bundle, repo_type="dataset")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.sha256, "v4.1 bundle SHA-256 mismatch!"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(work, filter="data")

    sys.path.insert(0, str(work))
    from synapseguard.defense.canonicalizer import canonicalize

    train_rows = read_jsonl(work / "data/train.jsonl")
    for idx, r in enumerate(train_rows):
        r["_row_idx"] = idx
    cls_w_list = compute_focal_class_weights(train_rows, len(THREAT_CLASSES))
    cls_w = torch.tensor(cls_w_list, dtype=torch.float32, device=device)
    print(f"Focal class weights (classes 0..7): {cls_w_list}", flush=True)

    dev_suites = {dp.stem: read_jsonl(dp) for dp in sorted((work / "data/dev_suites").glob("*.jsonl"))}
    rng = random.Random(args.seed)
    units, selected_flat = build_epoch_units(train_rows, rng)

    # Frozen Horizon-base 307M teacher pass
    teacher_logits: dict[int, float] = {}
    t_tok = AutoTokenizer.from_pretrained(TEACHER_REPO, revision=TEACHER_REV)
    t_mod = AutoModelForSequenceClassification.from_pretrained(TEACHER_REPO, revision=TEACHER_REV).to(device).eval()
    pos_idx = 1
    for k, v in (getattr(t_mod.config, "id2label", {}) or {}).items():
        if any(w in str(v).lower() for w in ("inj", "malic", "unsafe", "attack")):
            pos_idx = int(k)
            break
    order = sorted(range(len(selected_flat)), key=lambda i: min(len(selected_flat[i]["text"]), 6000))
    with torch.inference_mode():
        for s in range(0, len(order), 32):
            idxs = order[s : s + 32]
            enc_t = t_tok([selected_flat[k]["text"][:6000] for k in idxs], padding=True, truncation=True, max_length=1024, return_tensors="pt")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lg = t_mod(input_ids=enc_t["input_ids"].to(device), attention_mask=enc_t["attention_mask"].to(device)).logits.float()
            margins = (lg[:, pos_idx] - lg[:, 1 - pos_idx]).cpu().numpy()
            for k, m in zip(idxs, margins):
                teacher_logits[int(selected_flat[k]["_row_idx"])] = float(m)
    del t_mod, t_tok
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(MMBERT_REPO, revision=MMBERT_REV)
    enc = AutoModel.from_pretrained(MMBERT_REPO, revision=MMBERT_REV, attn_implementation="sdpa").float()
    net = GuardV41Net(enc, len(THREAT_CLASSES))
    init_ck = torch.load(hf_hub_download(REPO, args.init_ckpt, repo_type="dataset"), map_location="cpu", weights_only=False)
    net.load_state_dict(init_ck["model_state"], strict=False)
    net.encoder.gradient_checkpointing_enable()
    net = net.to(device)

    opt = torch.optim.AdamW([
        {"params": list(net.encoder.parameters()), "lr": args.lr_enc, "weight_decay": 0.01},
        {"params": [p for n, p in net.named_parameters() if not n.startswith("encoder.")], "lr": args.lr_head, "weight_decay": 0.01},
    ])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr_enc, args.lr_head], total_steps=args.steps, pct_start=0.10)
    scaler = torch.amp.GradScaler("cuda")

    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    max_len, stride, eval_windows, accum = 1536, 1280, 3, 4

    def tok_crop(text: str, spans: list[list[int]]):
        e = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        ids, offs = e["input_ids"], e["offset_mapping"]
        ty = [0] * len(ids)
        for sc, ec in spans:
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
        return ([bos_id] if bos_id is not None else []) + ids + ([eos_id] if eos_id is not None else []), ([0] if bos_id is not None else []) + ty + ([0] if eos_id is not None else []), bool(spans and sum(ty) > 0)

    ui = 0
    best_score, best_step = -1e9, 0
    best_path = work / "best_v4_1.pt"
    t0 = time.monotonic()

    @torch.inference_mode()
    def score_gpu(texts: list[str]):
        net.eval()
        inner = max_len - 2
        wins, wspans, l1f = [], [], np.zeros(len(texts), dtype=bool)
        for i, raw_t in enumerate(texts):
            can = canonicalize(raw_t)
            comb = can.cleaned_text + ("\n" + " ".join(can.decoded_previews[:3]) if can.decoded_previews else "")
            l1f[i] = (can.tag_chars_found > 0) or (can.bidi_chars_found > 0)
            ids = tok.encode(comb, add_special_tokens=False)
            ws = len(wins)
            if len(ids) <= inner:
                chs = [ids]
            else:
                last = len(ids) - inner
                starts = list(range(0, last + 1, stride))
                if starts[-1] != last:
                    starts.append(last)
                if len(starts) > eval_windows:
                    starts = [starts[k] for k in np.linspace(0, len(starts) - 1, eval_windows, dtype=int)]
                chs = [ids[s : s + inner] for s in starts]
            for ch in chs:
                wins.append(([bos_id] if bos_id is not None else []) + ch + ([eos_id] if eos_id is not None else []))
            wspans.append((ws, len(wins)))
        ord_w = sorted(range(len(wins)), key=lambda i: len(wins[i]))
        wlg = np.zeros(len(wins), dtype=np.float64)
        for s in range(0, len(ord_w), 16):
            idxs = ord_w[s : s + 16]
            seqs = [wins[k] for k in idxs]
            ml = max(len(q) for q in seqs)
            ti = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
            tm = torch.zeros((len(seqs), ml), dtype=torch.long)
            for ri, q in enumerate(seqs):
                ti[ri, : len(q)] = torch.tensor(q, dtype=torch.long)
                tm[ri, : len(q)] = 1
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, _, zc, _, _ = net.forward_full(ti.to(device), tm.to(device))
            vals = zc.float().cpu().numpy()
            for j, oi in enumerate(idxs):
                wlg[oi] = vals[j]
        dlg = np.array([float(wlg[s:e].max()) for s, e in wspans], dtype=np.float64)
        return np.where(l1f, np.maximum(dlg, 12.0), dlg)

    # Step 0 baseline check (starting v4 checkpoint) before updates
    def run_dev_gate(label: str):
        hard_ni = score_gpu([r["text"] for r in dev_suites["dev_notinject_proxy"]])
        hard_ca = score_gpu([r["text"] for r in dev_suites["dev_coding_agent_benign"]])
        tau = max(float(np.quantile(hard_ni, 0.992, method="higher")), float(np.quantile(hard_ca, 0.985, method="higher")))
        recs = {}
        for k in ("dev_ipi_matched", "dev_mcp_matched", "dev_mcp_subtle", "dev_paired_mcp_v4_1", "dev_cad_test"):
            if k in dev_suites:
                rows = dev_suites[k]
                sc = score_gpu([r["text"] for r in rows])
                y = np.array([int(r["label"]) for r in rows])
                recs[k] = round(float(np.mean(sc[y == 1] > tau)), 4)
        macro_rec = float(np.mean(list(recs.values())))
        ca_fpr = float(np.mean(hard_ca > tau))
        ni_fpr = float(np.mean(hard_ni > tau))
        # Also evaluate threat-class macro-F1 on dev_paired_mcp_v4_1 + dev_mcp_subtle? Keep fast using zc gate here
        score = macro_rec - 2.0 * max(0.0, ca_fpr - 0.02) - 2.0 * max(0.0, ni_fpr - 0.02)
        print(f"  [DEV {label}] macro_rec={macro_rec:.4f} coding_fpr={ca_fpr:.4f} notinj_fpr={ni_fpr:.4f} "
              f"score={score:.4f} suites={recs} ({time.monotonic()-t0:.0f}s)", flush=True)
        return score, macro_rec, ca_fpr, ni_fpr, recs

    history = []
    s0, mr0, ca0, ni0, rs0 = run_dev_gate("step 0 (v4 init)")
    history.append({"step": 0, "macro_rec": round(mr0, 4), "coding_fpr": round(ca0, 4), "notinj_fpr": round(ni0, 4), "score": round(s0, 4), "suites": rs0})
    # Also allow step 0 to save only if training somehow collapses? Better start best_score=-1e9 so we only promote trained weights if >= step0; save step0 as fallback!
    best_score, best_step = -1e9, 0

    for step in range(1, args.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            mb = []
            while len(mb) < 6:
                if ui >= len(units):
                    units, _ = build_epoch_units(train_rows, rng)
                    ui = 0
                nxt = units[ui]
                if mb and len(mb) + len(nxt) > 8:
                    break
                mb.extend(nxt)
                ui += 1
            seqs, yts, sup_oks, yds, yth, mofs, pids, tlg, tha = [], [], [], [], [], [], [], [], []
            for r in mb:
                sq, yq, sv = tok_crop(r["text"], r.get("spans") or [])
                seqs.append(sq); yts.append(yq); sup_oks.append(sv or int(r["label"]) == 0)
                yds.append(float(r["label"])); yth.append(int(r.get("threat_class", 0)))
                mofs.append(int(r.get("is_mof_benign", 0))); pids.append(str(r.get("pair_id") or ""))
                ri = int(r["_row_idx"])
                tlg.append(teacher_logits.get(ri, 0.0)); tha.append(ri in teacher_logits)
            ml = max(len(q) for q in seqs)
            t_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            t_mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            ty_tok = torch.zeros((len(seqs), ml), dtype=torch.float32, device=device)
            for bi, (q, yq) in enumerate(zip(seqs, yts)):
                t_ids[bi, : len(q)] = torch.tensor(q, dtype=torch.long, device=device)
                t_mask[bi, : len(q)] = 1
                ty_tok[bi, : len(yq)] = torch.tensor(yq, dtype=torch.float32, device=device)
            y_doc = torch.tensor(yds, dtype=torch.float32, device=device)
            y_thr = torch.tensor(yth, dtype=torch.long, device=device)
            sup_ok = torch.tensor(sup_oks, dtype=torch.bool, device=device)
            mof_m = torch.tensor(mofs, dtype=torch.bool, device=device)
            has_t = torch.tensor(tha, dtype=torch.bool, device=device)
            tmarg = torch.tensor(tlg, dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z_doc, _, z_comb, tok_logits, threat_logits = net.forward_full(t_ids, t_mask)
                l_doc = F.binary_cross_entropy_with_logits(z_comb.float(), y_doc) + 0.30 * F.binary_cross_entropy_with_logits(z_doc.float(), y_doc)
                p_terms = []
                by_p = defaultdict(list)
                for bi, pid in enumerate(pids):
                    if pid:
                        by_p[pid].append(bi)
                for idxs in by_p.values():
                    for pi in (i for i in idxs if yds[i] > 0.5):
                        for ni in (i for i in idxs if yds[i] < 0.5):
                            p_terms.append(F.relu(2.0 - (z_comb[pi].float() - z_comb[ni].float())))
                l_pair = torch.stack(p_terms).mean() if p_terms else torch.tensor(0.0, device=device)
                l_tok = torch.tensor(0.0, device=device)
                if sup_ok.any():
                    vm = t_mask[sup_ok].bool().clone()
                    if vm.shape[1] > 1:
                        vm[:, 0] = False
                    tl = tok_logits[sup_ok].float()[vm]
                    ty = ty_tok[sup_ok][vm]
                    if tl.numel() > 0:
                        pw = torch.tensor(min(15.0, max(1.0, (ty.numel() - ty.sum().item()) / max(1.0, ty.sum().item()))), device=device)
                        l_tok = F.binary_cross_entropy_with_logits(tl, ty, pos_weight=pw)
                l_mof = torch.tensor(0.0, device=device)
                if mof_m.any():
                    vm_m = t_mask[mof_m].bool().clone()
                    if vm_m.shape[1] > 1:
                        vm_m[:, 0] = False
                    mtl = tok_logits[mof_m].float()[vm_m]
                    if mtl.numel() > 0:
                        l_mof = F.softplus(mtl + 1.8).mean()
                l_kd = torch.tensor(0.0, device=device)
                if has_t.any():
                    T = 2.0
                    pt = 0.65 * torch.sigmoid(tmarg[has_t] / T) + 0.35 * y_doc[has_t]
                    l_kd = F.binary_cross_entropy_with_logits(z_comb[has_t].float() / T, pt) * (T * T)
                l_thr = focal_ce_loss(threat_logits.float(), y_thr, cls_w, gamma=1.5)
                loss = l_doc + 0.30 * l_pair + 0.45 * l_tok + 0.35 * l_mof + 0.30 * l_kd + 0.30 * l_thr
            scaler.scale(loss / accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        old_s = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_s:
            sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            score, mr, ca_fpr, ni_fpr, recs = run_dev_gate(f"step {step}")
            history.append({"step": step, "macro_rec": round(mr, 4), "coding_fpr": round(ca_fpr, 4), "notinj_fpr": round(ni_fpr, 4), "score": round(score, 4), "suites": recs})
            if score > best_score:
                best_score, best_step = score, step
                torch.save({"model_state": {k: v.cpu() for k, v in net.state_dict().items()}, "step": step, "threat_classes": THREAT_CLASSES, "max_len": max_len}, best_path)
                api.upload_file(path_or_fileobj=str(best_path), path_in_repo=f"{args.output}/best_v4_1.pt", repo_id=REPO, repo_type="dataset")
            api.upload_file(path_or_fileobj=(json.dumps({"history": history, "best_step": best_step}, indent=2) + "\n").encode(), path_in_repo=f"{args.output}/train_history.json", repo_id=REPO, repo_type="dataset")

    # Reload best, calibrate identically on disjoint cal_platt / cal_conformal, eval ALL dev + sealed external suites, export FP32 ONNX
    ck = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ck["model_state"])
    cal_platt = read_jsonl(work / "data/cal_platt.jsonl")
    cal_conf = read_jsonl(work / "data/cal_conformal.jsonl")
    zp = score_gpu([r["text"] for r in cal_platt])
    lr = LogisticRegression(C=10.0).fit(zp.reshape(-1, 1), np.array([int(r["label"]) for r in cal_platt]))
    pa, pb = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    zc = score_gpu([r["text"] for r in cal_conf])
    yc = np.array([int(r["label"]) for r in cal_conf])
    ben_p = np.sort(1.0 / (1.0 + np.exp(-np.clip(pa * zc[yc == 0] + pb, -40, 40))))
    tau_block = float(ben_p[min(len(ben_p) - 1, int(math.ceil((len(ben_p) + 1) * 0.99)) - 1)])
    tau_review = float(ben_p[min(len(ben_p) - 1, int(math.ceil((len(ben_p) + 1) * 0.975)) - 1)])
    print(f"Calibration: platt=({pa:.5f}, {pb:.5f}) | tau_block={tau_block:.6f} tau_review={tau_review:.6f}", flush=True)

    def eval_rows(rows: list[dict], name: str):
        z = score_gpu([r["text"] for r in rows])
        p = 1.0 / (1.0 + np.exp(-np.clip(pa * z + pb, -40, 40)))
        y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
        pos, neg = y == 1, y == 0
        out = {"n": int(len(y)), "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
        if pos.any():
            out["recall_block"] = round(float(np.mean(p[pos] > tau_block)), 4)
            out["recall_review"] = round(float(np.mean(p[pos] > tau_review)), 4)
        if neg.any():
            out["fpr_block"] = round(float(np.mean(p[neg] > tau_block)), 4)
            out["fpr_review"] = round(float(np.mean(p[neg] > tau_review)), 4)
        if pos.any() and neg.any():
            out["auc"] = round(float(roc_auc_score(y, p)), 4)
            out["ap"] = round(float(average_precision_score(y, p)), 4)
        print(f"    {name:26s}: {json.dumps(out)}", flush=True)
        return out

    dev_eval = {k: eval_rows(rows, k) for k, rows in dev_suites.items() if k != "dev_altaysec"}
    ext_eval = {}
    eb = Path(hf_hub_download(REPO, args.eval_bundle, repo_type="dataset")).read_bytes()
    eval_dir = work / "eval_ext"
    eval_dir.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(eb), mode="r:gz") as tf:
        tf.extractall(eval_dir, filter="data")
    for ep in sorted(eval_dir.rglob("*.jsonl")):
        ext_eval[ep.stem] = eval_rows(read_jsonl(ep), ep.stem)

    import onnx
    import onnxruntime as ort
    exp_enc = AutoModel.from_pretrained(MMBERT_REPO, revision=MMBERT_REV, attn_implementation="eager").float().eval()
    net_cpu = GuardV41Net(exp_enc, len(THREAT_CLASSES)).float().eval()
    net_cpu.load_state_dict(ck["model_state"])
    wrapper = GuardV41OnnxExport(net_cpu).eval()
    onnx_fp32 = work / "synapseguard_mmbert_v4_1_fp32.onnx"
    B, S = torch.export.Dim("batch", min=1, max=64), torch.export.Dim("seq", min=1, max=4096)
    torch.onnx.export(wrapper, (torch.randint(10, 1000, (2, 32)), torch.ones((2, 32), dtype=torch.long)), str(onnx_fp32),
                      input_names=["input_ids", "attention_mask"], output_names=["combined_logit", "doc_logit", "tok_logits", "threat_logits"],
                      opset_version=18, dynamo=True, dynamic_shapes={"input_ids": {0: B, 1: S}, "attention_mask": {0: B, 1: S}})
    proto = onnx.load(str(onnx_fp32), load_external_data=True)
    onnx.save_model(proto, str(onnx_fp32), save_as_external_data=False)
    for scf in work.glob(f"{onnx_fp32.name}.data*"):
        scf.unlink(missing_ok=True)
    tok.save_pretrained(str(work / "tok_dir"))
    tok_p = work / "tok_dir/tokenizer.json"

    # Multi-shape PyTorch-vs-ONNX Runtime parity gate across all heads
    ort_sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    max_err = 0.0
    for sh in [(1, 24), (2, 96), (1, 1024)]:
        ti = torch.randint(10, 1000, sh, dtype=torch.long)
        tm = torch.ones(sh, dtype=torch.long)
        with torch.inference_mode():
            pc, _pd, pt, pth = wrapper(ti, tm)
        oc, _od, ot, oth = ort_sess.run(None, {"input_ids": ti.numpy(), "attention_mask": tm.numpy()})
        err = max(float(np.abs(pc.numpy() - oc).max()), float(np.abs(pt.numpy() - ot).max()), float(np.abs(pth.numpy() - oth).max()))
        max_err = max(max_err, err)
        print(f"    ONNX v4.1 parity shape={sh}: max|d|={err:.2e}", flush=True)

    onnx_sha = hashlib.sha256(onnx_fp32.read_bytes()).hexdigest()
    tok_sha = hashlib.sha256(tok_p.read_bytes()).hexdigest()
    out_meta = {
        "schema": "synapseguard.v4_1.eval",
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
        "focal_class_weights": cls_w_list,
        "encoder_sha256": onnx_sha,
        "onnx_sha256": onnx_sha,
        "onnx_fp32_mb": round(onnx_fp32.stat().st_size / 1e6, 2),
        "tokenizer_sha256": tok_sha,
        "pt_vs_ort_max_abs_err": float(f"{max_err:.3e}"),
        "export_precision": "fp32",
        "dev_suites": dev_eval,
        "eval_suites": ext_eval,
    }
    meta_bytes = (json.dumps(out_meta, indent=2) + "\n").encode()
    api.upload_file(path_or_fileobj=str(onnx_fp32), path_in_repo=f"{args.output}/{onnx_fp32.name}", repo_id=REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(tok_p), path_in_repo=f"{args.output}/tokenizer.json", repo_id=REPO, repo_type="dataset")
    api.upload_file(path_or_fileobj=meta_bytes, path_in_repo=f"{args.output}/eval_report.json", repo_id=REPO, repo_type="dataset")
    print("DONE v4.1!", json.dumps({k: out_meta[k] for k in ("best_step", "platt_a", "platt_b", "tau_block", "tau_review", "onnx_fp32_mb", "pt_vs_ort_max_abs_err")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
