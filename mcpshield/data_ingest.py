"""Ingest permissive HF datasets into normalized JSONL."""

import hashlib, json

SCHEMA = ["id", "family", "surface", "label", "is_hard_benign", "payload", "context",
          "tool_schema", "expected_arg_check", "source", "license", "is_synthetic", "lang", "split"]


def normalize(row, source, license_):
    rec = {k: row.get(k) for k in SCHEMA if k not in ("source", "license", "split")}
    rec["source"] = source
    rec["license"] = license_
    rec["split"] = None
    if not rec.get("id"):
        rec["id"] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16]
    return rec


def ingest(rows, source, license_):
    return [normalize(r, source, license_) for r in rows]
