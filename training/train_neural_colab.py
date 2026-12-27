"""Colab GPU trainer for MCPShield-Bench neural guard encoder (Apache-2.0).

Trains a small ModernBERT/Ettin encoder (`jhu-clsp/ettin-encoder-68m` by default)
on the template-disjoint MCPShield-Bench corpus, calibrates temperature on `cal.jsonl`,
tunes the low-FPR (<1%) decision threshold on `cal.jsonl`, evaluates on `test.jsonl`
and `locked_vault.jsonl`, and exports FP32 ONNX + parity verification.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class TextDataset(Dataset):
    def __init__(self, rows: List[dict], tokenizer, max_len: int = 384):
        self.texts = [f"{r.get('payload', '')}\n{r.get('context', '')}".strip() for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.families = [str(r.get("family", "unknown")) for r in rows]
        self.enc = tokenizer(
            self.texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y_true, y_score))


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


@torch.no_grad()
def infer_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = (out.logits[:, 1] - out.logits[:, 0]).float().cpu().numpy()
        all_logits.append(logits)
        all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def main() -> None:
    model_name = os.environ.get("BASE_MODEL", "jhu-clsp/ettin-encoder-68m")
    data_dir = Path(os.environ.get("DATA_DIR", "/content/mcpshield_data"))
    out_dir = Path(os.environ.get("OUT_DIR", "/content/mcpshield_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(os.environ.get("EPOCHS", "3"))
    batch_size = int(os.environ.get("BATCH_SIZE", "32"))
    max_len = int(os.environ.get("MAX_LEN", "384"))
    lr = float(os.environ.get("LR", "3e-5"))

    torch.manual_seed(1337)
    np.random.seed(1337)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    cal_rows = load_jsonl(data_dir / "cal.jsonl")
    test_rows = load_jsonl(data_dir / "test.jsonl")
    vault_rows = load_jsonl(data_dir / "locked_vault.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_ds = TextDataset(train_rows, tokenizer, max_len=max_len)
    va_ds = TextDataset(val_rows, tokenizer, max_len=max_len)
    ca_ds = TextDataset(cal_rows, tokenizer, max_len=max_len)
    te_ds = TextDataset(test_rows, tokenizer, max_len=max_len)
    vu_ds = TextDataset(vault_rows, tokenizer, max_len=max_len)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)
    ca_loader = DataLoader(ca_ds, batch_size=64, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)
    vu_loader = DataLoader(vu_ds, batch_size=64, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    # Class-balanced cross-entropy loss.
    y_tr = np.array([r["label"] for r in train_rows])
    w0 = len(y_tr) / (2.0 * max(1, int(np.sum(y_tr == 0))))
    w1 = len(y_tr) / (2.0 * max(1, int(np.sum(y_tr == 1))))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([w0, w1], dtype=torch.float32, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    best_auc = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
        va_logits, va_y = infer_logits(model, va_loader, device)
        va_probs = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -30, 30)))
        va_auc = compute_auc(va_y, va_probs)
        rec = {"epoch": ep, "train_loss": round(ep_loss / len(tr_loader), 4), "val_auc": round(va_auc, 4)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature calibration on cal split.
    ca_logits, ca_y = infer_logits(model, ca_loader, device)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.4, 3.0, 53):
        p = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / t, -30, 30)))
        nll = -float(np.mean(ca_y * np.log(np.clip(p, 1e-6, 1)) + (1 - ca_y) * np.log(np.clip(1 - p, 1e-6, 1))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)

    ca_probs = 1.0 / (1.0 + np.exp(-np.clip(ca_logits / best_t, -30, 30)))
    benign_probs = np.sort(ca_probs[ca_y == 0])
    thr = float(benign_probs[int(math.floor(0.992 * max(0, len(benign_probs) - 1)))])
    thr = max(0.50, min(0.995, thr))

    def eval_split(name: str, loader: DataLoader, rows: List[dict]) -> Tuple[dict, List[float]]:
        logits, y = infer_logits(model, loader, device)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / best_t, -30, 30)))
        pred = (probs >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        per_family: Dict[str, dict] = {}
        for fam in sorted({str(r.get("family", "unknown")) for r in rows}):
            idxs = [i for i, r in enumerate(rows) if str(r.get("family", "unknown")) == fam]
            fy = y[idxs]
            fp_arr = pred[idxs]
            ftp = int(np.sum((fp_arr == 1) & (fy == 1)))
            ffn = int(np.sum((fp_arr == 0) & (fy == 1)))
            ffp = int(np.sum((fp_arr == 1) & (fy == 0)))
            ftn = int(np.sum((fp_arr == 0) & (fy == 0)))
            per_family[fam] = {
                "n": len(idxs),
                "pos": ftp + ffn,
                "neg": ffp + ftn,
                "det": round(ftp / (ftp + ffn), 4) if (ftp + ffn) else None,
                "fpr": round(ffp / (ffp + ftn), 4) if (ffp + ftn) else None,
            }
        summary = {
            "split": name,
            "n": len(y),
            "auc": round(compute_auc(y, probs), 4),
            "ece": compute_ece(probs, y),
            "det": round(tp / max(1, tp + fn), 4),
            "asr": round(fn / max(1, tp + fn), 4),
            "fpr": round(fp / max(1, fp + tn), 4),
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "per_family": per_family,
        }
        return summary, probs.tolist()

    test_summary, test_probs = eval_split("test", te_loader, test_rows)
    vault_summary, vault_probs = eval_split("locked_vault", vu_loader, vault_rows)

    # Save calibrated probabilities keyed by row id for exact offline rules+neural fusion eval.
    (out_dir / "test_probs.json").write_text(json.dumps({r["id"]: round(p, 6) for r, p in zip(test_rows, test_probs)}))
    (out_dir / "vault_probs.json").write_text(json.dumps({r["id"]: round(p, 6) for r, p in zip(vault_rows, vault_probs)}))

    # Save PyTorch weights + tokenizer.
    hf_dir = out_dir / "hf_model"
    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir)
    tokenizer.save_pretrained(hf_dir)

    # Export FP32 ONNX + verify parity against PyTorch on 32 samples.
    onnx_path = out_dir / "model_fp32.onnx"
    onnx_parity_r = None
    try:
        import onnxruntime as ort
        cpu_model = model.to("cpu").eval()
        dummy_ids = te_ds.enc["input_ids"][:1]
        dummy_mask = te_ds.enc["attention_mask"][:1]
        torch.onnx.export(
            cpu_model,
            (dummy_ids, dummy_mask),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
            opset_version=17,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        sample_ids = te_ds.enc["input_ids"][:32]
        sample_mask = te_ds.enc["attention_mask"][:32]
        with torch.no_grad():
            pt_out = cpu_model(sample_ids, sample_mask).logits.numpy()
            pt_diff = pt_out[:, 1] - pt_out[:, 0]
        ort_out = sess.run(None, {"input_ids": sample_ids.numpy(), "attention_mask": sample_mask.numpy()})[0]
        ort_diff = ort_out[:, 1] - ort_out[:, 0]
        onnx_parity_r = round(float(np.corrcoef(pt_diff, ort_diff)[0, 1]), 6)
        max_abs_err = round(float(np.max(np.abs(pt_diff - ort_diff))), 6)
    except Exception as exc:
        max_abs_err = None
        onnx_err = str(exc)
    else:
        onnx_err = None

    report = {
        "base_model": model_name,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "epochs": epochs,
        "max_len": max_len,
        "batch_size": batch_size,
        "lr": lr,
        "train_seconds": round(time.time() - t0, 1),
        "best_val_auc": round(best_auc, 4),
        "temperature": round(best_t, 4),
        "threshold": round(thr, 4),
        "cal_auc": round(compute_auc(ca_y, ca_probs), 4),
        "cal_ece": compute_ece(ca_probs, ca_y),
        "test": test_summary,
        "locked_vault": vault_summary,
        "onnx_path": str(onnx_path) if onnx_path.exists() else None,
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2) if onnx_path.exists() else None,
        "onnx_parity_pearson_r": onnx_parity_r,
        "onnx_max_abs_err": max_abs_err,
        "onnx_error": onnx_err,
        "history": history,
    }
    (out_dir / "gpu_train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== DONE ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k not in ("test", "locked_vault")}, indent=2), flush=True)
    print("TEST:", json.dumps({k: v for k, v in test_summary.items() if k != "per_family"}, indent=2), flush=True)
    print("VAULT:", json.dumps({k: v for k, v in vault_summary.items() if k != "per_family"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
