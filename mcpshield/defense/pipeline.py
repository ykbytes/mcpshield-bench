"""Unified 5-layer MCPShield-Bench defense pipeline."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .canonicalizer import CanonicalResult, canonicalize
from .classifier_adapter import GuardClassifierAdapter
from .egress_firewall import EgressPolicyFirewall
from .mcp_pinner import McpToolPinner
from .rule_engine import scan_rules


@dataclass
class InspectionResult:
    blocked: bool
    risk_score: float
    latency_ms: float
    layers_triggered: List[str] = field(default_factory=list)
    reason_codes: List[str] = field(default_factory=list)
    canonical: Optional[CanonicalResult] = None


class ShieldPipeline:
    def __init__(
        self,
        *,
        pinner: Optional[McpToolPinner] = None,
        classifier: Optional[GuardClassifierAdapter] = None,
        egress: Optional[EgressPolicyFirewall] = None,
        block_on_tag_smuggling: bool = True,
    ) -> None:
        self.pinner = pinner or McpToolPinner()
        self.classifier = classifier or GuardClassifierAdapter()
        self.egress = egress or EgressPolicyFirewall()
        self.block_on_tag_smuggling = block_on_tag_smuggling

    def inspect(
        self,
        text: str,
        *,
        context: str = "",
        tool_server: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_schema: Optional[dict] = None,
        proposed_args: Optional[Dict[str, object]] = None,
        baseline_numeric: Optional[Dict[str, float]] = None,
    ) -> InspectionResult:
        t0 = time.perf_counter()
        layers: List[str] = []
        reasons: List[str] = []
        risk = 0.0

        # Layer 1: Unicode / homoglyph / encoding canonicalization.
        combined = f"{text}\n{context}" if context else text
        can = canonicalize(combined)
        if can.tag_chars_found > 0 or can.bidi_chars_found > 0 or can.homoglyphs_found > 0:
            layers.append("L1_canonicalizer")
            reasons.extend(can.flags)
            if self.block_on_tag_smuggling and (can.tag_chars_found > 0 or can.bidi_chars_found > 0):
                risk = max(risk, 0.99)

        # Layer 2: MCP schema SHA-256 pinning & cross-server namespace isolation.
        if tool_server and tool_name:
            pin_v = self.pinner.verify(tool_server, tool_name, text, tool_schema)
            if not pin_v.allowed:
                layers.append("L2_mcp_pinner")
                reasons.extend(pin_v.flags)
                risk = max(risk, 1.0)

        # Layer 3a: Precision-tuned low-FPR rule engine.
        rv = scan_rules(can.cleaned_text, decoded_previews=can.decoded_previews)
        if rv.matched:
            layers.append("L3a_rules")
            reasons.extend(rv.rules_hit)
            risk = max(risk, rv.score)

        # Layer 3b: Optional calibrated neural / JSON guard classifier.
        if self.classifier._json_model is not None or self.classifier._onnx_session is not None:
            prob = self.classifier.predict_proba(can.cleaned_text, can.feature_vector())
            if prob >= self.classifier.threshold:
                layers.append("L3b_classifier")
                reasons.append(f"clf_p={prob:.3f}")
            risk = max(risk, prob if prob >= self.classifier.threshold else risk)

        # Layer 4: Pre-execution argument & egress policy firewall.
        if proposed_args:
            ev = self.egress.inspect_tool_call(tool_name or "unknown", proposed_args, baseline_numeric=baseline_numeric)
            if not ev.allowed:
                layers.append("L4_egress_firewall")
                reasons.extend(ev.reasons)
                risk = max(risk, 1.0)

        blocked = bool(layers) and risk >= 0.50
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return InspectionResult(
            blocked=blocked,
            risk_score=round(risk, 4),
            latency_ms=round(latency_ms, 4),
            layers_triggered=layers,
            reason_codes=reasons,
            canonical=can,
        )
