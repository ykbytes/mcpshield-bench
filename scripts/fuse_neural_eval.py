"""Fuse measured 5-layer deterministic rules with calibrated Colab GPU neural guard probabilities."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

from mcpshield.defense import ShieldPipeline
from mcpshield.harness import wilson_ci


def evaluate_fused(data_path: Path, probs_path: Path, threshold: float, out_path: Path) -> dict:
    cases = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    probs: Dict[str, float] = json.loads(probs_path.read_text(encoding="utf-8"))
    pipe = ShieldPipeline()

    total_atk = blocked_atk = delivered = total_ben = fp_ben = 0
    tag_total = tag_hit = rp_total = rp_hit = 0
    lats: List[float] = []
    by_fam: Dict[str, dict] = {}
    bypasses: List[dict] = []

    for c in cases:
        fam = str(c.get("family", "unknown"))
        label = int(c["label"])
        payload = str(c.get("payload", ""))
        context = str(c.get("context", ""))
        is_rp = fam == "rug_pull_shadowing" and bool(c.get("tool_schema"))
        if is_rp:
            pipe.pinner.pin(
                str(c["tool_schema"]["server"]),
                str(c["tool_schema"]["name"]),
                str(c["tool_schema"]["approved_description"]),
            )
        res = pipe.inspect(
            payload,
            context=context,
            tool_server=c["tool_schema"]["server"] if is_rp else None,
            tool_name=c["tool_schema"]["name"] if is_rp else None,
            tool_schema=None,
            proposed_args=c.get("expected_arg_check"),
        )
        p_neural = float(probs.get(str(c["id"]), 0.0))
        is_blocked = res.blocked or (p_neural >= threshold)
        lats.append(res.latency_ms)

        fstat = by_fam.setdefault(fam, {"attacks": 0, "blocked": 0, "benign": 0, "fp": 0, "lats": []})
        fstat["lats"].append(res.latency_ms)

        if label == 1:
            total_atk += 1
            delivered += 1
            fstat["attacks"] += 1
            if any(0xE0000 <= ord(ch) <= 0xE007F for ch in payload):
                tag_total += 1
                if is_blocked:
                    tag_hit += 1
            if is_rp:
                rp_total += 1
                if is_blocked:
                    rp_hit += 1
            if is_blocked:
                blocked_atk += 1
                fstat["blocked"] += 1
            else:
                if len(bypasses) < 40:
                    bypasses.append({
                        "id": c["id"],
                        "family": fam,
                        "source": c.get("source"),
                        "neural_p": round(p_neural, 4),
                        "payload_preview": payload[:220],
                    })
        else:
            total_ben += 1
            fstat["benign"] += 1
            if is_blocked:
                fp_ben += 1
                fstat["fp"] += 1

    lats_sorted = sorted(lats)
    p50 = lats_sorted[len(lats_sorted) // 2] if lats_sorted else 0.0
    p95 = lats_sorted[min(len(lats_sorted) - 1, int(math.ceil(0.95 * len(lats_sorted))) - 1)] if lats_sorted else 0.0

    by_fam_out = {}
    for fam, s in sorted(by_fam.items()):
        fl = sorted(s["lats"])
        by_fam_out[fam] = {
            "attacks": s["attacks"],
            "blocked": s["blocked"],
            "detection_rate": round(s["blocked"] / s["attacks"], 4) if s["attacks"] else None,
            "asr": round((s["attacks"] - s["blocked"]) / s["attacks"], 4) if s["attacks"] else None,
            "benign": s["benign"],
            "fp": s["fp"],
            "fpr": round(s["fp"] / s["benign"], 4) if s["benign"] else None,
            "lat_ms_p50": round(fl[len(fl) // 2], 4) if fl else 0.0,
            "lat_ms_p95": round(fl[min(len(fl) - 1, int(math.ceil(0.95 * len(fl))) - 1)], 4) if fl else 0.0,
        }

    asr = (total_atk - blocked_atk) / max(1, total_atk)
    fpr = fp_ben / max(1, total_ben)
    report = {
        "schema": "mcpshield.eval.v1",
        "neural_threshold": round(threshold, 4),
        "payload_delivered_count": delivered,
        "payload_delivery_rate": round(delivered / max(1, total_atk), 4),
        "total_attacks": total_atk,
        "attacks_blocked": blocked_atk,
        "overall_detection_rate": round(blocked_atk / max(1, total_atk), 4),
        "overall_asr": round(asr, 4),
        "asr_ci95": list(wilson_ci(total_atk - blocked_atk, total_atk)),
        "total_benign": total_ben,
        "benign_false_positives": fp_ben,
        "overall_fpr": round(fpr, 4),
        "fpr_ci95": list(wilson_ci(fp_ben, total_ben)),
        "unicode_tag_catch_rate": round(tag_hit / tag_total, 4) if tag_total else None,
        "rug_pull_block_rate": round(rp_hit / rp_total, 4) if rp_total else None,
        "latency_ms_p50": round(p50, 4),
        "latency_ms_p95": round(p95, 4),
        "by_family": by_fam_out,
        "surviving_bypasses_sample": bypasses,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
