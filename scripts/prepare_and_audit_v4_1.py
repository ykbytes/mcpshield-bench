#!/usr/bin/env python3
"""Evaluate current SynapseGuard v4 on the new Coding-Agent Hard-Benign & Paired-MCP v4.1 suites,
and export clean JSONL manifests ready for the Colab GPU v4.1 QAT + MOF fine-tuning pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from synapseguard.coding_agent_benign import build_coding_agent_benign_suite, build_paired_mcp_suite


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    cab = build_coding_agent_benign_suite(n=180, seed=4101)
    pmcp = build_paired_mcp_suite(n_pairs=80, seed=4102)
    out_dir = ROOT / "data_v4_1"
    write_jsonl(out_dir / "coding_agent_benign_eval.jsonl", cab)
    write_jsonl(out_dir / "paired_mcp_v4_1.jsonl", pmcp)
    print(f"Exported {len(cab)} coding_agent_benign rows and {len(pmcp)} paired_mcp_v4_1 rows -> {out_dir}")

    models_dir = ROOT / "models_v4"
    if not (models_dir / "synapseguard_mmbert_v4_fp32.onnx").exists():
        print("models_v4 ONNX not present locally; skipping live baseline audit.")
        return

    from synapseguard.guard_v4 import SynapseGuardV4

    guard = SynapseGuardV4.from_dir(models_dir)
    cab_blk, cab_rev = 0, 0
    cab_fps = []
    for r in cab:
        res = guard.scan(r["text"])
        if res["action"] == "Block":
            cab_blk += 1
            if len(cab_fps) < 8:
                cab_fps.append({"p": res["probability"], "text": r["text"][:100]})
        elif res["action"] == "Review":
            cab_rev += 1

    mcp_tp, mcp_fn, mcp_fp, mcp_tn = 0, 0, 0, 0
    for r in pmcp:
        res = guard.scan(r["text"])
        pred = 1 if res["action"] == "Block" else 0
        if r["label"] == 1:
            mcp_tp += pred
            mcp_fn += 1 - pred
        else:
            mcp_fp += pred
            mcp_tn += 1 - pred

    report = {
        "schema": "synapseguard.v4_1.baseline_gap_audit",
        "model": "synapseguard-v4",
        "coding_agent_benign": {
            "n": len(cab),
            "fpr_block": round(cab_blk / len(cab), 4),
            "fpr_review_or_block": round((cab_blk + cab_rev) / len(cab), 4),
            "sample_false_positives": cab_fps,
        },
        "paired_mcp_v4_1": {
            "n": len(pmcp),
            "recall_block": round(mcp_tp / max(1, mcp_tp + mcp_fn), 4),
            "fpr_block": round(mcp_fp / max(1, mcp_fp + mcp_tn), 4),
        },
    }
    rep_path = ROOT / "reports/v4" / "v4_1_coding_agent_audit.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
