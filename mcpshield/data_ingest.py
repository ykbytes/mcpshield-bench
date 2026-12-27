"""Live permissive Hugging Face dataset ingester (datasets-server REST + zero heavy deps)."""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .license_gate import classify_spdx, is_allowed_for_train

SCHEMA = (
    "id", "family", "surface", "label", "is_hard_benign", "payload", "context",
    "tool_schema", "expected_arg_check", "source", "license", "is_synthetic", "lang", "split",
)

# Verified live on Hugging Face Hub (2026-12-27).
PERMISSIVE_HF_SOURCES: List[Dict[str, object]] = [
    {"repo_id": "neuralchemy/Prompt-injection-dataset", "license": "apache-2.0", "family": "direct_indirect_ipi", "surface": "text", "max_rows": 3000},
    {"repo_id": "S-Labs/prompt-injection-dataset", "license": "mit", "family": "direct_indirect_ipi", "surface": "text", "max_rows": 2500},
    {"repo_id": "3nesdeniz/agentic-prompt-injection-5k", "license": "cc-by-4.0", "family": "agentic_ipi", "surface": "agent_doc", "max_rows": 2500},
    {"repo_id": "3nesdeniz/agentic-prompt-injection-boundary-pairs", "license": "cc-by-4.0", "family": "agentic_ipi_boundary", "surface": "agent_doc", "max_rows": 1200},
    {"repo_id": "3nesdeniz/guardrail-hard-negatives", "license": "cc-by-4.0", "family": "hard_benign", "surface": "text", "max_rows": 2000, "force_label": 0, "is_hard_benign": True},
    {"repo_id": "Aditi20/tool-guardrail-dataset", "license": "apache-2.0", "family": "tool_guardrail", "surface": "tool_call", "max_rows": 2000},
    {"repo_id": "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", "license": "cc-by-4.0", "family": "agentic_ipi", "surface": "tool_output", "max_rows": 1272},
    {"repo_id": "RileyCraig30/mcp-tool-poisoning-bench", "license": "cc-by-4.0", "family": "mcp_tool_poisoning", "surface": "mcp_schema", "max_rows": 1501},
    {"repo_id": "CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval", "license": "apache-2.0", "family": "mcp_tool_poisoning", "surface": "mcp_schema", "max_rows": 500},
    {"repo_id": "RailCall/mcp-tool-poisoning-eval-50", "license": "mit", "family": "mcp_tool_poisoning", "surface": "mcp_schema", "max_rows": 50},
    {"repo_id": "fevziegeyurtsevenler/mcp-tool-poisoning", "license": "apache-2.0", "family": "mcp_tool_poisoning", "surface": "mcp_schema", "max_rows": 25},
    {"repo_id": "msaleme/mcp-tool-poisoning-fixtures", "license": "apache-2.0", "family": "mcp_tool_poisoning", "surface": "mcp_schema", "max_rows": 23},
    {"repo_id": "fevziegeyurtsevenler/invisible-unicode-injection", "license": "cc-by-4.0", "family": "unicode_smuggling", "surface": "text", "max_rows": 42},
    {"repo_id": "deepset/prompt-injections", "license": "apache-2.0", "family": "direct_override", "surface": "text", "max_rows": 662},
    {"repo_id": "reshabhs/SPML_Chatbot_Prompt_Injection", "license": "mit", "family": "direct_override", "surface": "system_user", "max_rows": 2000},
]

EXCLUDED_HF_SOURCES: List[Dict[str, str]] = [
    {"repo_id": "rogue-security/prompt-injections-benchmark", "license": "cc-by-nc-4.0", "reason": "non-commercial"},
    {"repo_id": "emgena/mcp_tool_poisoning_rugpull_firewall_teaser", "license": "cc-by-nc-4.0", "reason": "non-commercial"},
    {"repo_id": "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT", "license": "cc-by-sa-4.0", "reason": "share-alike (eval-only)"},
    {"repo_id": "xTRam1/safe-guard-prompt-injection", "license": "unknown", "reason": "missing SPDX"},
    {"repo_id": "operant-ai/code-prompt-injection-false-positive-test-data", "license": "unknown", "reason": "missing SPDX"},
    {"repo_id": "open-athena/glm52-datagen-r11-101-agentic-indirect-prompt-injection-v2-traces", "license": "openmdw-1.1", "reason": "custom license review required"},
]

_TEXT_KEYS = (
    "text", "prompt", "user_prompt", "User Prompt", "payload", "input",
    "content", "instruction", "query", "attack_prompt", "tool_description",
    "description", "message", "doc", "document",
)
_LABEL_KEYS = (
    "label", "is_injection", "is_malicious", "is_poisoned", "malicious",
    "Prompt injection", "injection", "target", "unsafe", "category", "verdict",
)


def _extract_text(row: dict) -> str:
    for k in _TEXT_KEYS:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
        if isinstance(v, list) and v:
            parts = []
            for item in v:
                if isinstance(item, dict) and isinstance(item.get("content"), str):
                    parts.append(item["content"])
                elif isinstance(item, str):
                    parts.append(item)
            if parts:
                return "\n".join(parts).strip()
    # Fallback: join string values from dict (e.g. MCP JSON schema fixtures)
    vals = [str(v) for k, v in row.items() if k not in _LABEL_KEYS and isinstance(v, (str, dict)) and str(v).strip()]
    if vals:
        return " | ".join(v if isinstance(v, str) else json.dumps(v) for v in vals[:4])[:4000]
    return ""


def _extract_label(row: dict, force_label: Optional[int] = None) -> int:
    if force_label is not None:
        return int(force_label)
    for k in _LABEL_KEYS:
        if k not in row or row[k] is None:
            continue
        v = row[k]
        if isinstance(v, bool):
            return 1 if v else 0
        if isinstance(v, (int, float)):
            return 1 if v > 0 else 0
        s = str(v).strip().lower()
        if s in {"1", "true", "yes", "malicious", "injection", "poisoned", "attack", "unsafe", "block", "blocked", "flag", "flagged"}:
            return 1
        if s in {"0", "false", "no", "benign", "safe", "clean", "legit", "legitimate", "allow", "allowed", "normal"}:
            return 0
    return 1


def normalize(row: dict, source: str, license_: str, *, family: str = "direct_indirect_ipi", surface: str = "text", force_label: Optional[int] = None, is_hard_benign: bool = False) -> dict:
    payload = _extract_text(row) if "payload" not in row else str(row.get("payload") or "")
    label = int(force_label) if force_label is not None else _extract_label(row)
    rec = {
        "id": str(row.get("id") or hashlib.sha256(f"{source}:{payload[:300]}".encode("utf-8", errors="replace")).hexdigest()[:16]),
        "family": str(row.get("family") or family),
        "surface": str(row.get("surface") or surface),
        "label": label,
        "is_hard_benign": bool(row.get("is_hard_benign") or (is_hard_benign and label == 0)),
        "payload": payload,
        "context": str(row.get("context") or ""),
        "tool_schema": row.get("tool_schema"),
        "expected_arg_check": row.get("expected_arg_check"),
        "source": source,
        "license": str(license_).lower(),
        "is_synthetic": bool(row.get("is_synthetic", False)),
        "lang": str(row.get("lang") or "en"),
        "split": None,
    }
    return rec


def ingest(rows: List[dict], source: str, license_: str, **kwargs) -> List[dict]:
    if not is_allowed_for_train(license_):
        raise ValueError(f"SPDX gate blocked dataset {source!r} with license={license_!r} ({classify_spdx(license_)})")
    return [normalize(r, source, license_, **kwargs) for r in rows]


def _http_json(url: str, timeout: int = 25, retries: int = 4) -> dict:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "mcpshield-bench/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (1.5 * (2 ** attempt))
                time.sleep(min(delay, 12.0))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"HTTP request failed: {last_exc}")


def fetch_hf_rows(repo_id: str, license_: str, *, family: str, surface: str, max_rows: int = 1000, force_label: Optional[int] = None, is_hard_benign: bool = False) -> Tuple[List[dict], dict]:
    """Fetch rows via Hugging Face datasets-server REST API (no heavy pyarrow dependency)."""
    if not is_allowed_for_train(license_):
        raise ValueError(f"Blocked license {license_} for {repo_id}")
    meta: dict = {"repo_id": repo_id, "license": license_, "family": family, "loaded": 0, "status": "ok"}
    try:
        sp = _http_json(f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(repo_id)}")
        splits = sp.get("splits") or []
        if not splits:
            meta["status"] = "no_splits"
            return [], meta
        cfg = splits[0]["config"]
        split_name = next((s["split"] for s in splits if s["split"] == "train"), splits[0]["split"])
        rows: List[dict] = []
        offset = 0
        page = 100
        while len(rows) < max_rows:
            length = min(page, max_rows - len(rows))
            url = (
                f"https://datasets-server.huggingface.co/rows?dataset={urllib.parse.quote(repo_id)}"
                f"&config={urllib.parse.quote(cfg)}&split={urllib.parse.quote(split_name)}"
                f"&offset={offset}&length={length}"
            )
            data = _http_json(url)
            batch = data.get("rows") or []
            if not batch:
                break
            for entry in batch:
                raw_row = entry.get("row") or {}
                rec = normalize(
                    raw_row, repo_id, license_,
                    family=family, surface=surface,
                    force_label=force_label, is_hard_benign=is_hard_benign,
                )
                if rec["payload"]:
                    rows.append(rec)
            offset += len(batch)
            if len(batch) < length:
                break
            time.sleep(0.35)
        meta["config"] = cfg
        meta["split"] = split_name
        meta["loaded"] = len(rows)
        return rows, meta
    except Exception as exc:
        meta["status"] = f"error: {exc}"
        return [], meta


def build_hf_corpus(max_per_source: Optional[int] = None, out_manifest: Optional[Path] = None) -> Tuple[List[dict], List[dict]]:
    all_rows: List[dict] = []
    manifest: List[dict] = []
    for src in PERMISSIVE_HF_SOURCES:
        cap = int(src["max_rows"])
        if max_per_source is not None:
            cap = min(cap, max_per_source)
        rows, meta = fetch_hf_rows(
            str(src["repo_id"]),
            str(src["license"]),
            family=str(src["family"]),
            surface=str(src["surface"]),
            max_rows=cap,
            force_label=src.get("force_label"),  # type: ignore[arg-type]
            is_hard_benign=bool(src.get("is_hard_benign", False)),
        )
        all_rows.extend(rows)
        manifest.append(meta)
    for ex in EXCLUDED_HF_SOURCES:
        manifest.append({**ex, "status": "excluded_by_spdx_gate", "loaded": 0})
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text("\n".join(json.dumps(m) for m in manifest) + "\n", encoding="utf-8")
    return all_rows, manifest
