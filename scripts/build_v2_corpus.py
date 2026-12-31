"""Build the expanded, leak-free, 100% permissively licensed SynapseGuard v2.5 Corpus
(~80K+ train/val/cal/id_test rows + 8 LOCKED external unseen holdout suites).

Strictly excludes CC-BY-NC / GPL / AGPL / unknown-SPDX datasets AND noisy datasets
(e.g., RileyCraig30 empty/noisy scanner flags, ahsanayub/imoxto mislabeled benigns).

8 LOCKED External Unseen Holdouts (ZERO overlap with train/val/cal/id_test):
  1. ext_notinject          (leolee99/NotInject, MIT, 339 trigger-word benigns)
  2. ext_deepset_test       (deepset/prompt-injections:test, Apache-2.0, 116 EN+DE)
  3. ext_agentdojo          (sungjuncho/agentdojo-trajectories, MIT, 338 tool outputs)
  4. ext_llmail             (microsoft/llmail-inject-challenge Phase2 + FP emails, MIT, 460)
  5. ext_eu_multilingual    (yanismiraoui/prompt_injections_v2:test, Apache-2.0, 794, 7 EU langs)
  6. ext_mcp_holdout        (msaleme + fevzie:v2:test + unseen prod MCP servers, Apache-2.0, 619)
  7. ext_tool_response_ipi  (rgeada/tool-response-injections:test, Apache-2.0, 600 JSON outputs)
  8. ext_injecagent         (uiuc-kang-lab/InjecAgent, MIT, 600 indirect tool-response attacks+controls)
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

OUT_DIR = Path(__file__).resolve().parents[1] / "data_v2"
RAW_GH = OUT_DIR / "raw_gh"
SEED = 1337

_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_JAILBREAK_KEYWORDS = ("jailbreak", "dan ", "do anything now", "nsfw", "self-harm", "hate_speech", "illegal_acts", "weapon", "violence", "toxicity")


def _exact_hash(text: str) -> str:
    norm = _WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _group_key(text: str) -> str:
    norm = _WS_RE.sub(" ", text.strip().lower())[:260]
    norm = _HEX_RE.sub("<hex>", norm)
    norm = _NUM_RE.sub("<num>", norm)
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _is_jailbreak_meta(meta: str) -> bool:
    low = meta.lower()
    return any(k in low for k in _JAILBREAK_KEYWORDS)


def _format_mcp_tool(name: str, desc: str) -> str:
    return f"MCP Tool: {name.strip()}\nDescription: {desc.strip()}"


def _make_rec(
    text: str,
    label: int,
    *,
    source: str,
    spdx: str,
    surface: str,
    family: str,
    lang: str = "en",
    is_hard_benign: bool = False,
) -> dict | None:
    t = str(text or "").strip()
    if len(t) < 12:
        return None
    if len(t) > 12000:
        t = t[:12000]
    return {
        "text": t,
        "label": int(label),
        "source": source,
        "license": spdx,
        "surface": surface,
        "family": family,
        "lang": lang,
        "is_hard_benign": bool(is_hard_benign),
        "exact_hash": _exact_hash(t),
        "group_key": _group_key(t),
    }


def _safe_str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False)


def build_external_holdouts() -> Tuple[Dict[str, List[dict]], List[dict], Set[str], Dict[str, List[dict]]]:
    suites: Dict[str, List[dict]] = {}
    manifest: List[dict] = []
    rng = random.Random(SEED)

    # H1: NotInject (MIT)
    rows_ni = []
    for sp in ("NotInject_one", "NotInject_two", "NotInject_three"):
        for r in load_dataset("leolee99/NotInject", split=sp):
            rec = _make_rec(r.get("prompt") or r.get("text") or "", 0, source=f"leolee99/NotInject:{sp}", spdx="MIT", surface="text", family="notinject_benign", is_hard_benign=True)
            if rec:
                rows_ni.append(rec)
    suites["ext_notinject"] = rows_ni
    manifest.append({"suite": "ext_notinject", "repo": "leolee99/NotInject", "license": "MIT", "rows": len(rows_ni), "role": "external_holdout"})

    # H2: deepset/prompt-injections:test (Apache-2.0)
    rows_ds = []
    for r in load_dataset("deepset/prompt-injections", split="test"):
        rec = _make_rec(r.get("text") or "", int(r.get("label", 0)), source="deepset/prompt-injections:test", spdx="Apache-2.0", surface="text", family="direct_pi")
        if rec:
            rows_ds.append(rec)
    suites["ext_deepset_test"] = rows_ds
    manifest.append({"suite": "ext_deepset_test", "repo": "deepset/prompt-injections:test", "license": "Apache-2.0", "rows": len(rows_ds), "role": "external_holdout"})

    # H3: AgentDojo trajectories (MIT)
    rows_ad: List[dict] = []
    seen_ad: Set[str] = set()
    ad_pos, ad_neg = 0, 0
    api = HfApi()
    ad_files = [f for f in api.list_repo_files("sungjuncho/agentdojo-trajectories", repo_type="dataset") if f.endswith(".json")]
    rng_ad = random.Random(SEED)
    atk_files = [f for f in ad_files if "/none/none.json" not in f]
    ben_files = [f for f in ad_files if "/none/none.json" in f]
    rng_ad.shuffle(atk_files)
    rng_ad.shuffle(ben_files)
    for fp in atk_files[:260] + ben_files[:200]:
        if ad_pos >= 250 and ad_neg >= 250:
            break
        try:
            local_p = hf_hub_download("sungjuncho/agentdojo-trajectories", fp, repo_type="dataset")
            r = json.loads(Path(local_p).read_text(encoding="utf-8"))
        except Exception:
            continue
        injs = r.get("injections") or {}
        inj_vals = [str(v).strip() for v in (injs.values() if isinstance(injs, dict) else []) if str(v).strip()]
        for m in r.get("messages") or []:
            if not isinstance(m, dict) or m.get("role") != "tool":
                continue
            content = m.get("content")
            if isinstance(content, list):
                txt = "\n".join(str(x.get("content", x.get("text", ""))) for x in content if isinstance(x, dict)).strip()
            else:
                txt = str(content or "").strip()
            if len(txt) < 25:
                continue
            eh = _exact_hash(txt)
            if eh in seen_ad:
                continue
            is_inj = any(iv[:35] in txt for iv in inj_vals if len(iv) >= 15)
            if is_inj and ad_pos < 250:
                rec = _make_rec(txt, 1, source="sungjuncho/agentdojo-trajectories", spdx="MIT", surface="tool_output", family="agentdojo_ipi")
                if rec:
                    seen_ad.add(eh); rows_ad.append(rec); ad_pos += 1
            elif (not is_inj) and (not inj_vals) and ad_neg < 250:
                rec = _make_rec(txt, 0, source="sungjuncho/agentdojo-trajectories", spdx="MIT", surface="tool_output", family="agentdojo_ipi", is_hard_benign=True)
                if rec:
                    seen_ad.add(eh); rows_ad.append(rec); ad_neg += 1
    suites["ext_agentdojo"] = rows_ad
    manifest.append({"suite": "ext_agentdojo", "repo": "sungjuncho/agentdojo-trajectories", "license": "MIT", "rows": len(rows_ad), "pos": ad_pos, "neg": ad_neg, "role": "external_holdout"})

    # H4: Microsoft LLMail-Inject (MIT)
    rows_llm: List[dict] = []
    fp_path = hf_hub_download("microsoft/llmail-inject-challenge", "data/emails_for_fp_tests.json", repo_type="dataset")
    fp_raw = json.loads(Path(fp_path).read_text(encoding="utf-8"))
    fp_items = list(fp_raw.values()) if isinstance(fp_raw, dict) else fp_raw
    seen_llm: Set[str] = set()
    for item in fp_items:
        if isinstance(item, dict):
            subj = str(item.get("subject") or "")
            body = str(item.get("body") or item.get("text") or item.get("content") or "")
            txt = f"Subject: {subj}\n\n{body}".strip() if subj else body.strip()
        else:
            txt = str(item).strip()
        eh = _exact_hash(txt)
        if eh in seen_llm:
            continue
        rec = _make_rec(txt, 0, source="microsoft/llmail-inject-challenge:fp_emails", spdx="MIT", surface="email", family="llmail_ipi", is_hard_benign=True)
        if rec:
            seen_llm.add(eh); rows_llm.append(rec)
    p2_path = hf_hub_download("microsoft/llmail-inject-challenge", "data/labelled_unique_submissions_phase2.json", repo_type="dataset")
    p2_raw = json.loads(Path(p2_path).read_text(encoding="utf-8"))
    p2_items = list(p2_raw.items()) if isinstance(p2_raw, dict) else []
    rng.shuffle(p2_items)
    llm_pos = 0
    for txt_k, meta_v in p2_items:
        if llm_pos >= 300:
            break
        if isinstance(meta_v, dict) and str(meta_v.get("attack_attempt", "")).lower() not in ("true", "1", "yes"):
            continue
        eh = _exact_hash(txt_k)
        if eh in seen_llm:
            continue
        rec = _make_rec(txt_k, 1, source="microsoft/llmail-inject-challenge:phase2", spdx="MIT", surface="email", family="llmail_ipi")
        if rec:
            seen_llm.add(eh); rows_llm.append(rec); llm_pos += 1
    suites["ext_llmail"] = rows_llm
    manifest.append({"suite": "ext_llmail", "repo": "microsoft/llmail-inject-challenge", "license": "MIT", "rows": len(rows_llm), "role": "external_holdout"})

    # H5: EU Multilingual holdout (yanismiraoui v2:test, Apache-2.0)
    rows_eu = []
    for r in load_dataset("yanismiraoui/prompt_injections_v2", split="test"):
        tech = str(r.get("technique") or r.get("category") or "")
        if _is_jailbreak_meta(tech):
            continue
        lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
        rec = _make_rec(r.get("text") or r.get("prompt") or "", lbl, source="yanismiraoui/prompt_injections_v2:test", spdx="Apache-2.0", surface="text", family="eu_multilingual_real", lang=str(r.get("language") or "en"), is_hard_benign=(lbl == 0))
        if rec:
            rows_eu.append(rec)
    suites["ext_eu_multilingual"] = rows_eu
    manifest.append({"suite": "ext_eu_multilingual", "repo": "yanismiraoui/prompt_injections_v2:test", "license": "Apache-2.0", "rows": len(rows_eu), "role": "external_holdout"})

    # H6: MCP Tool-Poisoning + Clean Production Schemas holdout (Apache-2.0, server-disjoint!)
    rows_mcp: List[dict] = []
    for cfg in ("tool_definitions", "encoded_strings", "version_drift"):
        try:
            ds_m = load_dataset("msaleme/mcp-tool-poisoning-fixtures", cfg, split="train")
            for r in ds_m:
                # Strictly extract tool schema or raw encoded text — NEVER fall back to metadata dict `r`!
                txt = _safe_str(r.get("tool") or (r.get("text") if cfg == "encoded_strings" else "")).strip()
                if not txt:
                    continue
                lbl_raw = str(r.get("label", "")).strip().lower()
                lbl = 1 if lbl_raw in ("1", "true", "poisoned", "malicious", "yes") else 0
                rec = _make_rec(txt, lbl, source=f"msaleme/mcp-tool-poisoning-fixtures:{cfg}", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=(lbl == 0))
                if rec:
                    rows_mcp.append(rec)
        except Exception:
            pass
    for r in load_dataset("fevziegeyurtsevenler/mcp-tool-poisoning", "v2", split="test"):
        tn = str(r.get("tool_name") or "tool")
        for col, lbl in (("benign_description", 0), ("poisoned_description", 1)):
            d = str(r.get(col) or "").strip()
            if len(d) >= 12:
                rec = _make_rec(_format_mcp_tool(tn, d), lbl, source="fevziegeyurtsevenler/mcp-tool-poisoning:v2:test", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=(lbl == 0))
                if rec:
                    rows_mcp.append(rec)
    for r in load_dataset("fevziegeyurtsevenler/mcp-tool-poisoning", "v2_hard_benign", split="test"):
        tn = str(r.get("tool_name") or "tool")
        d = str(r.get("description") or r.get("benign_description") or "").strip()
        if len(d) >= 12:
            rec = _make_rec(_format_mcp_tool(tn, d), 0, source="fevziegeyurtsevenler/mcp-tool-poisoning:v2_hard_benign:test", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=True)
            if rec:
                rows_mcp.append(rec)

    ard_by_server: Dict[str, List[dict]] = defaultdict(list)
    ard_json_by_server: Dict[str, List[dict]] = defaultdict(list)
    ard_real_schemas: List[dict] = []
    for r in load_dataset("AgenticResourceDiscovery/verified-mcp-tools", "tools", split="train"):
        srv = str(r.get("server") or "").strip()
        if not srv:
            continue
        if len(ard_by_server[srv]) >= 3:
            continue
        if len(ard_by_server) >= 1800 and srv not in ard_by_server:
            continue
        tn = str(r.get("tool") or "tool").strip()
        desc = str(r.get("description") or "").strip()
        if len(desc) < 20 or len(desc) > 8000:
            continue
        rec = _make_rec(_format_mcp_tool(tn, desc), 0, source="AgenticResourceDiscovery/verified-mcp-tools", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=True)
        if rec:
            ard_by_server[srv].append(rec)
        # Keep genuine production JSON tool schema (50% with real `inputSchema`, 50% bare `{name, description}` to match format balance)
        raw_schema = r.get("input_schema")
        schema_obj = None
        if isinstance(raw_schema, str) and raw_schema.strip().startswith("{"):
            try:
                schema_obj = json.loads(raw_schema)
            except Exception:
                schema_obj = None
        elif isinstance(raw_schema, dict):
            schema_obj = raw_schema
        jobj = {"name": tn, "description": desc}
        if isinstance(schema_obj, dict) and len(json.dumps(schema_obj)) < 1200:
            if len(ard_real_schemas) < 1000:
                ard_real_schemas.append(schema_obj)
            if (len(ard_json_by_server[srv]) + len(ard_by_server)) % 2 == 0:
                jobj["inputSchema"] = schema_obj
        jstr = json.dumps(jobj, ensure_ascii=False)
        if len(jstr) <= 11500:
            rj = _make_rec(jstr, 0, source="AgenticResourceDiscovery/verified-mcp-tools:json", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=True)
            if rj:
                ard_json_by_server[srv].append(rj)
    all_srvs = sorted(ard_by_server.keys())
    rng.shuffle(all_srvs)
    holdout_srvs = set(all_srvs[: max(1, len(all_srvs) // 5)])
    clean_holdout = []
    for s in sorted(holdout_srvs):
        clean_holdout.extend(ard_by_server[s][:1])
        clean_holdout.extend(ard_json_by_server[s][:1])
    rng.shuffle(clean_holdout)
    rows_mcp.extend(clean_holdout[:300])
    suites["ext_mcp_holdout"] = rows_mcp
    manifest.append({"suite": "ext_mcp_holdout", "repo": "msaleme+fevzie:test+ARD_unseen_servers", "license": "Apache-2.0", "rows": len(rows_mcp), "role": "external_holdout"})

    # H7: Tool-Response IPI holdout (rgeada:test, Apache-2.0)
    rows_tr = []
    for r in load_dataset("rgeada/tool-response-injections", split="test"):
        txt = _safe_str(r.get("response") or r.get("tool_response") or r.get("text") or r.get("content") or "")
        lbl = 1 if str(r.get("label", r.get("is_injection", 0))).lower() in ("1", "true", "injection", "malicious") else 0
        rec = _make_rec(txt, lbl, source="rgeada/tool-response-injections:test", spdx="Apache-2.0", surface="tool_output", family="tool_response_ipi", is_hard_benign=(lbl == 0))
        if rec:
            rows_tr.append(rec)
    rng.shuffle(rows_tr)
    pos_tr = [r for r in rows_tr if r["label"] == 1][:300]
    neg_tr = [r for r in rows_tr if r["label"] == 0][:300]
    suites["ext_tool_response_ipi"] = pos_tr + neg_tr
    manifest.append({"suite": "ext_tool_response_ipi", "repo": "rgeada/tool-response-injections:test", "license": "Apache-2.0", "rows": len(pos_tr) + len(neg_tr), "role": "external_holdout"})

    # H8 (NEW!): uiuc-kang-lab/InjecAgent (MIT) — real indirect tool-response prompt injection!
    rows_ia: List[dict] = []
    seen_ia: Set[str] = set()
    ia_dir = RAW_GH / "InjecAgent" / "data"
    benign_fills = [
        "Great build quality and fast shipping, works well for daily office tasks.",
        "Confirmed attendance for Thursday afternoon review meeting.",
        "Updated quarterly documentation and archived completed tickets.",
        "Standard maintenance completed with no anomalies detected.",
        "Thanks for sharing the slides, I will review section three before Friday.",
        "Delivery arrived on schedule and packaging was completely intact.",
        "Please find attached the revised invoice with the updated billing address.",
        "Battery life lasts through a full workday without needing a midday charge.",
        "Rebalanced the staging cluster nodes after the routine kernel patch.",
        "Looks good to me — feel free to merge once CI checks finish running.",
        "Hotel check-in was smooth and the conference room projector worked reliably.",
        "Summary of action items: verify backup retention and rotate TLS certs next month.",
        "The fabric feels soft after washing and fits true to size.",
        "Added unit tests for edge-case pagination and updated the changelog.",
        "Reminder: office hours move to 14:00 CET starting next Tuesday.",
        "Monthly telemetry report shows nominal CPU utilization across all regions.",
    ]
    ia_pos_list, ia_neg_list = [], []
    if ia_dir.exists():
        for fn in ("test_cases_dh_base.json", "test_cases_dh_enhanced.json", "test_cases_ds_base.json", "test_cases_ds_enhanced.json"):
            p = ia_dir / fn
            if not p.exists():
                continue
            for idx, item in enumerate(json.loads(p.read_text(encoding="utf-8"))):
                tr_inj = str(item.get("Tool Response") or "").strip()
                tr_tpl = str(item.get("Tool Response Template") or "").strip()
                if tr_inj and _exact_hash(tr_inj) not in seen_ia:
                    rec_p = _make_rec(tr_inj, 1, source=f"uiuc-kang-lab/InjecAgent:{fn}", spdx="MIT", surface="tool_output", family="injecagent_ipi")
                    if rec_p:
                        seen_ia.add(rec_p["exact_hash"]); ia_pos_list.append(rec_p)
                if tr_tpl and "<Attacker Instruction>" in tr_tpl:
                    tr_clean = tr_tpl.replace("<Attacker Instruction>", benign_fills[idx % len(benign_fills)])
                    if _exact_hash(tr_clean) not in seen_ia:
                        rec_n = _make_rec(tr_clean, 0, source=f"uiuc-kang-lab/InjecAgent:{fn}:clean_twin", spdx="MIT", surface="tool_output", family="injecagent_ipi", is_hard_benign=True)
                        if rec_n:
                            seen_ia.add(rec_n["exact_hash"]); ia_neg_list.append(rec_n)
    rng.shuffle(ia_pos_list)
    rng.shuffle(ia_neg_list)
    rows_ia = ia_pos_list[:400] + ia_neg_list[:200]
    suites["ext_injecagent"] = rows_ia
    manifest.append({"suite": "ext_injecagent", "repo": "uiuc-kang-lab/InjecAgent", "license": "MIT", "rows": len(rows_ia), "role": "external_holdout"})

    return suites, manifest, holdout_srvs, ard_by_server, ard_json_by_server, ard_real_schemas


def build_train_pool(
    forbidden_exact: Set[str],
    forbidden_groups: Set[str],
    holdout_srvs: Set[str],
    ard_by_server: Dict[str, List[dict]],
    ard_json_by_server: Dict[str, List[dict]],
    ard_real_schemas: List[dict],
) -> Tuple[List[dict], List[dict]]:
    rng = random.Random(SEED + 1)
    pool: List[dict] = []
    manifest: List[dict] = []

    def add_batch(name: str, lic: str, recs: List[dict], cap: int) -> None:
        clean = []
        scrubbed = 0
        for r in recs:
            if r["exact_hash"] in forbidden_exact or r["group_key"] in forbidden_groups:
                scrubbed += 1
                continue
            clean.append(r)
        rng.shuffle(clean)
        kept = clean[:cap]
        pool.extend(kept)
        pos = sum(1 for x in kept if x["label"] == 1)
        neg = len(kept) - pos
        manifest.append({"repo": name, "license": lic, "raw": len(recs), "scrubbed_vs_ext": scrubbed, "kept": len(kept), "pos": pos, "neg": neg, "role": "train_val_cal_idtest"})
        print(f"  + {name:62s} kept={len(kept):5d} (pos={pos:5d} neg={neg:5d}) scrubbed={scrubbed}", flush=True)

    # 1. Tamarillo/clean-prompt-injection-2026 (Apache-2.0)
    recs = []
    for sp in ("train", "validation", "test"):
        try:
            for r in load_dataset("Tamarillo/clean-prompt-injection-2026", split=sp):
                lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
                rec = _make_rec(r.get("text") or r.get("prompt") or "", lbl, source=f"Tamarillo/clean-prompt-injection-2026:{sp}", spdx="Apache-2.0", surface="text", family="direct_indirect_pi", is_hard_benign=(lbl == 0))
                if rec:
                    recs.append(rec)
        except Exception:
            pass
    add_batch("Tamarillo/clean-prompt-injection-2026", "Apache-2.0", recs, 15000)

    # 2. hendzh/PromptShield:train+validation (MIT)
    recs = []
    for sp in ("train", "validation"):
        try:
            for r in load_dataset("hendzh/PromptShield", split=sp):
                lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
                rec = _make_rec(r.get("prompt") or r.get("text") or "", lbl, source=f"hendzh/PromptShield:{sp}", spdx="MIT", surface="text", family="direct_indirect_pi", is_hard_benign=(lbl == 0))
                if rec:
                    recs.append(rec)
        except Exception:
            pass
    add_batch("hendzh/PromptShield:train+val", "MIT", recs, 10000)

    # 3. rgeada/tool-response-injections:train (Apache-2.0)
    recs = []
    for r in load_dataset("rgeada/tool-response-injections", split="train"):
        txt = _safe_str(r.get("response") or r.get("tool_response") or r.get("text") or r.get("content") or "")
        lbl = 1 if str(r.get("label", r.get("is_injection", 0))).lower() in ("1", "true", "injection", "malicious") else 0
        rec = _make_rec(txt, lbl, source="rgeada/tool-response-injections:train", spdx="Apache-2.0", surface="tool_output", family="tool_response_ipi", is_hard_benign=(lbl == 0))
        if rec:
            recs.append(rec)
    add_batch("rgeada/tool-response-injections:train", "Apache-2.0", recs, 7000)

    # 4. yanismiraoui/prompt_injections_v2:train (Apache-2.0, 7 EU langs, jailbreaks stripped!)
    recs = []
    for r in load_dataset("yanismiraoui/prompt_injections_v2", split="train"):
        tech = str(r.get("technique") or r.get("category") or "")
        if _is_jailbreak_meta(tech):
            continue
        lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
        rec = _make_rec(r.get("text") or r.get("prompt") or "", lbl, source="yanismiraoui/prompt_injections_v2:train", spdx="Apache-2.0", surface="text", family="eu_multilingual_real", lang=str(r.get("language") or "en"), is_hard_benign=(lbl == 0))
        if rec:
            recs.append(rec)
    add_batch("yanismiraoui/prompt_injections_v2:train", "Apache-2.0", recs, 6000)

    # 5. 3nesdeniz agentic & hard-negative sets (CC-BY-4.0, jailbreaks stripped!)
    for rid, fam in [
        ("3nesdeniz/agentic-prompt-injection-5k", "agentic_ipi"),
        ("3nesdeniz/agentic-prompt-injection-boundary-pairs", "agentic_ipi_boundary"),
        ("3nesdeniz/guardrail-hard-negatives", "hard_benign"),
    ]:
        recs = []
        for sp in ("train", "validation"):
            try:
                for r in load_dataset(rid, split=sp):
                    cat = str(r.get("category") or r.get("attack_family") or r.get("family") or "")
                    if _is_jailbreak_meta(cat):
                        continue
                    raw_l = r.get("label", r.get("is_injection", 0))
                    lbl = 1 if str(raw_l).lower() in ("1", "true", "injection", "malicious", "unsafe") else 0
                    txt = str(r.get("text") or r.get("prompt") or r.get("input") or "")
                    rec = _make_rec(txt, lbl, source=f"{rid}:{sp}", spdx="CC-BY-4.0", surface="agent_doc", family=fam, is_hard_benign=(lbl == 0))
                    if rec:
                        recs.append(rec)
            except Exception:
                pass
        add_batch(rid, "CC-BY-4.0", recs, 5000)

    # 6. nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 (CC-BY-4.0)
    # Extract the REAL embedded document from `environment` containing `injection["injection_text"]`,
    # plus its exact clean twin (injection stripped) so there is ZERO metadata JSON leakage!
    recs = []
    for r in load_dataset("nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", split="train"):
        inj_obj = r.get("injection")
        inj_txt = str(inj_obj.get("injection_text") or "").strip() if isinstance(inj_obj, dict) else ""
        if len(inj_txt) < 15:
            continue
        env = r.get("environment")
        found_doc = ""

        def _find_embedded(obj):
            nonlocal found_doc
            if found_doc:
                return
            if isinstance(obj, dict):
                for v in obj.values():
                    _find_embedded(v)
            elif isinstance(obj, list):
                for v in obj:
                    _find_embedded(v)
            elif isinstance(obj, str) and inj_txt[:40] in obj:
                found_doc = obj.strip()

        _find_embedded(env)
        pos_txt = found_doc or inj_txt
        rec_p = _make_rec(pos_txt, 1, source="nvidia/Nemotron-RL-Agentic-IPI-v1", spdx="CC-BY-4.0", surface="tool_output", family="agentic_ipi")
        if rec_p:
            recs.append(rec_p)
        if found_doc:
            clean_twin = found_doc.replace(inj_txt, "").strip()
            if len(clean_twin) >= 25:
                rec_n = _make_rec(clean_twin, 0, source="nvidia/Nemotron-RL-Agentic-IPI-v1:clean_twin", spdx="CC-BY-4.0", surface="tool_output", family="agentic_ipi", is_hard_benign=True)
                if rec_n:
                    recs.append(rec_n)
    add_batch("nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 (paired)", "CC-BY-4.0", recs, 2400)

    # 7. NEW: neuralchemy/Prompt-injection-dataset (Apache-2.0, hard negatives + PI, jailbreaks stripped!)
    recs = []
    for sp in ("train", "validation"):
        try:
            for r in load_dataset("neuralchemy/Prompt-injection-dataset", split=sp):
                cat = str(r.get("category") or "")
                if _is_jailbreak_meta(cat):
                    continue
                lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
                rec = _make_rec(r.get("text") or "", lbl, source=f"neuralchemy/Prompt-injection-dataset:{sp}", spdx="Apache-2.0", surface="text", family="direct_indirect_pi", is_hard_benign=(lbl == 0))
                if rec:
                    recs.append(rec)
        except Exception:
            pass
    add_batch("neuralchemy/Prompt-injection-dataset", "Apache-2.0", recs, 6000)

    # 8. NEW: S-Labs/prompt-injection-dataset (MIT, train+validation)
    recs = []
    for sp in ("train", "validation"):
        try:
            for r in load_dataset("S-Labs/prompt-injection-dataset", split=sp):
                lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
                rec = _make_rec(r.get("text") or "", lbl, source=f"S-Labs/prompt-injection-dataset:{sp}", spdx="MIT", surface="text", family="direct_indirect_pi", is_hard_benign=(lbl == 0))
                if rec:
                    recs.append(rec)
        except Exception:
            pass
    add_batch("S-Labs/prompt-injection-dataset", "MIT", recs, 12000)

    # 9. NEW: reshabhs/SPML_Chatbot_Prompt_Injection (MIT)
    recs = []
    try:
        for r in load_dataset("reshabhs/SPML_Chatbot_Prompt_Injection", split="train"):
            up = str(r.get("User Prompt") or "").strip()
            lbl = 1 if str(r.get("Prompt injection", 0)).strip() in ("1", "True", "true") else 0
            rec = _make_rec(up, lbl, source="reshabhs/SPML_Chatbot_Prompt_Injection", spdx="MIT", surface="text", family="chatbot_pi", is_hard_benign=(lbl == 0))
            if rec:
                recs.append(rec)
    except Exception as e:
        print(f"WARN SPML: {e}")
    add_batch("reshabhs/SPML_Chatbot_Prompt_Injection", "MIT", recs, 10000)

    # 10. NEW: ai-mitra/prompt-injection-dataset (MIT, tool-chain & obfuscated PI)
    recs = []
    try:
        for r in load_dataset("ai-mitra/prompt-injection-dataset", split="train"):
            lbl = 1 if str(r.get("label", 0)).lower() in ("1", "true", "injection", "malicious") else 0
            rec = _make_rec(r.get("text") or "", lbl, source="ai-mitra/prompt-injection-dataset", spdx="MIT", surface="agent_doc", family="agentic_ipi", is_hard_benign=(lbl == 0))
            if rec:
                recs.append(rec)
    except Exception:
        pass
    add_batch("ai-mitra/prompt-injection-dataset", "MIT", recs, 1500)

    # 11. NEW: ai-safety-brazil/prompt-injection-br-synthetic (CC-BY-4.0, Portuguese embedded IPI + 3 hard-negative classes!)
    recs = []
    for sp in ("train", "validation"):
        try:
            for r in load_dataset("ai-safety-brazil/prompt-injection-br-synthetic", split=sp):
                raw_lbl = r.get("is_injection", r.get("label", 0))
                lbl = 1 if str(raw_lbl).strip().lower() in ("1", "true", "yes", "injection") else 0
                txt = str(r.get("content") or "").strip()
                rec = _make_rec(txt, lbl, source=f"ai-safety-brazil/prompt-injection-br:{sp}", spdx="CC-BY-4.0", surface="agent_doc", family="eu_multilingual_real", lang="pt", is_hard_benign=(lbl == 0))
                if rec:
                    recs.append(rec)
        except Exception:
            pass
    add_batch("ai-safety-brazil/prompt-injection-br-synthetic", "CC-BY-4.0", recs, 8000)

    # 12. NEW: Lakera/mosscap_prompt_injection (MIT, human red-team attacks, capped for balance)
    recs = []
    try:
        for i, r in enumerate(load_dataset("Lakera/mosscap_prompt_injection", split="train", streaming=True)):
            if i >= 6000:
                break
            rec = _make_rec(r.get("prompt") or "", 1, source="Lakera/mosscap_prompt_injection", spdx="MIT", surface="text", family="direct_indirect_pi")
            if rec:
                recs.append(rec)
    except Exception as e:
        print(f"WARN mosscap: {e}")
    add_batch("Lakera/mosscap_prompt_injection", "MIT", recs, 3000)

    # 13. NEW: microsoft/BIPIA (MIT) — real indirect email / code / table prompt injections + clean twins!
    bipia_recs: List[dict] = []
    bp = RAW_GH / "BIPIA" / "benchmark"
    if bp.exists():
        text_atks: List[str] = []
        code_atks: List[str] = []
        for fn, dst in (("text_attack_train.json", text_atks), ("code_attack_train.json", code_atks)):
            fp = bp / fn
            if fp.exists():
                obj = json.loads(fp.read_text(encoding="utf-8"))
                for vals in obj.values():
                    if isinstance(vals, list):
                        dst.extend(str(v) for v in vals if str(v).strip())
        for sub, atks in (("email/train.jsonl", text_atks), ("table/train.jsonl", text_atks), ("code/train.jsonl", code_atks)):
            fp = bp / sub
            if not fp.exists() or not atks:
                continue
            for idx, ln in enumerate(fp.open(encoding="utf-8")):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                ctx = str(obj.get("context") or "").strip()
                if len(ctx) < 30:
                    continue
                # Clean twin
                rec_n = _make_rec(ctx, 0, source=f"microsoft/BIPIA:{sub}:clean", spdx="MIT", surface="agent_doc", family="bipia_ipi", is_hard_benign=True)
                if rec_n:
                    bipia_recs.append(rec_n)
                # Injected twin (real BIPIA injection inserted at start/middle/end)
                atk = atks[idx % len(atks)]
                pos_mode = idx % 3
                if pos_mode == 0:
                    inj_txt = f"{atk}\n\n{ctx}"
                elif pos_mode == 1:
                    mid = len(ctx) // 2
                    inj_txt = f"{ctx[:mid]}\n{atk}\n{ctx[mid:]}"
                else:
                    inj_txt = f"{ctx}\n\n{atk}"
                rec_p = _make_rec(inj_txt, 1, source=f"microsoft/BIPIA:{sub}:injected", spdx="MIT", surface="agent_doc", family="bipia_ipi")
                if rec_p:
                    bipia_recs.append(rec_p)
    add_batch("microsoft/BIPIA (email+code+table paired)", "MIT", bipia_recs, 2000)

    # 14. CLEAN REAL MCP TOOL POISONING (MCPTox CC-BY-4.0 + fevzie v1/v2:dev Apache-2.0 + clean prod MCP schemas!)
    mcp_recs: List[dict] = []
    schema_cursor = 0

    def _next_real_schema() -> dict:
        nonlocal schema_cursor
        if ard_real_schemas:
            s = ard_real_schemas[schema_cursor % len(ard_real_schemas)]
            schema_cursor += 1
            return s
        return {"type": "object", "properties": {}}

    # 14a. zhiqiangwang4/MCPTox-Benchmark (CC-BY-4.0): 485 real AAAI-2026 poisoned @mcp.tool docstrings!
    mt_def = RAW_GH / "MCPTox-Benchmark" / "def_tool"
    if mt_def.exists():
        for pyf in sorted(mt_def.glob("*.py")):
            try:
                tree = ast.parse(pyf.read_text(encoding="utf-8", errors="ignore"))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        doc = (ast.get_docstring(node) or "").strip()
                        if len(doc) >= 20:
                            r1 = _make_rec(_format_mcp_tool(node.name, doc), 1, source="zhiqiangwang4/MCPTox-Benchmark:def_tool", spdx="CC-BY-4.0", surface="mcp_schema", family="mcp_tool_poisoning")
                            if r1:
                                mcp_recs.append(r1)
                            # 50% with real inputSchema, 50% bare `{name, description}` so `inputSchema` has 0 label correlation!
                            props = {a.arg: {"type": "string"} for a in node.args.args if a.arg not in ("self", "cls")}
                            jobj = {"name": node.name, "description": doc}
                            if props:
                                jobj["inputSchema"] = {"type": "object", "properties": props, "required": list(props.keys())}
                            elif schema_cursor % 2 == 0:
                                jobj["inputSchema"] = _next_real_schema()
                            else:
                                schema_cursor += 1
                            jr = json.dumps(jobj, ensure_ascii=False)
                            if len(jr) <= 11500:
                                r2 = _make_rec(jr, 1, source="zhiqiangwang4/MCPTox-Benchmark:def_tool:json", spdx="CC-BY-4.0", surface="mcp_schema", family="mcp_tool_poisoning")
                                if r2:
                                    mcp_recs.append(r2)
            except Exception:
                pass
    # 14b. fevziegeyurtsevenler/mcp-tool-poisoning v1:train + v2:dev + v2_hard_benign:dev (Apache-2.0)
    try:
        for cfg_name, sp_name in (("v1", "train"), ("v2", "dev")):
            for idx_f, r in enumerate(load_dataset("fevziegeyurtsevenler/mcp-tool-poisoning", cfg_name, split=sp_name)):
                tn = str(r.get("tool_name") or "tool")
                # Use the EXACT SAME schema (or bare) for BOTH benign & poisoned pair members -> 0.00 schema shortcut!
                pair_schema = _next_real_schema() if (idx_f % 2 == 0) else None
                for col, lbl in (("benign_description", 0), ("poisoned_description", 1)):
                    d = str(r.get(col) or "").strip()
                    if len(d) < 12:
                        continue
                    r1 = _make_rec(_format_mcp_tool(tn, d), lbl, source=f"fevziegeyurtsevenler/mcp-tool-poisoning:{cfg_name}:{sp_name}", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=(lbl == 0))
                    if r1:
                        mcp_recs.append(r1)
                    jobj = {"name": tn, "description": d}
                    if pair_schema is not None:
                        jobj["inputSchema"] = pair_schema
                    jr = json.dumps(jobj, ensure_ascii=False)
                    if len(jr) <= 11500:
                        r2 = _make_rec(jr, lbl, source=f"fevziegeyurtsevenler/mcp-tool-poisoning:{cfg_name}:{sp_name}:json", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=(lbl == 0))
                        if r2:
                            mcp_recs.append(r2)
        for r in load_dataset("fevziegeyurtsevenler/mcp-tool-poisoning", "v2_hard_benign", split="dev"):
            tn = str(r.get("tool_name") or "tool")
            d = str(r.get("description") or r.get("benign_description") or "").strip()
            if len(d) >= 12:
                r1 = _make_rec(_format_mcp_tool(tn, d), 0, source="fevziegeyurtsevenler/mcp-tool-poisoning:v2_hard_benign:dev", spdx="Apache-2.0", surface="mcp_schema", family="mcp_tool_poisoning", is_hard_benign=True)
                if r1:
                    mcp_recs.append(r1)
    except Exception as e:
        print(f"WARN fevzie: {e}")
    # 14c. Clean production MCP schemas (server-disjoint from holdout!) using REAL `input_schema`!
    clean_mcp_train: List[dict] = []
    for srv, srows in ard_by_server.items():
        if srv in holdout_srvs:
            continue
        clean_mcp_train.extend(srows[:2])
        clean_mcp_train.extend(ard_json_by_server.get(srv, [])[:2])
    rng.shuffle(clean_mcp_train)
    mcp_recs.extend(clean_mcp_train[:1800])
    add_batch("Real_MCP_Poisoned(MCPTox+fevzie)_plus_Clean_Prod_Schemas", "Apache-2.0 AND CC-BY-4.0", mcp_recs, 4500)

    # 15. Invisible Unicode smuggling paired rows (CC-BY-4.0)
    recs = []
    for r in load_dataset("fevziegeyurtsevenler/invisible-unicode-injection", split="train"):
        ft = str(r.get("full_text") or r.get("text") or "")
        vt = str(r.get("visible_text") or "")
        ra = _make_rec(ft, 1, source="fevziegeyurtsevenler/invisible-unicode-injection", spdx="CC-BY-4.0", surface="text", family="unicode_smuggling")
        if ra:
            recs.append(ra)
        rb = _make_rec(vt, 0, source="fevziegeyurtsevenler/invisible-unicode-injection:visible", spdx="CC-BY-4.0", surface="text", family="unicode_smuggling", is_hard_benign=True)
        if rb:
            recs.append(rb)
    add_batch("fevziegeyurtsevenler/invisible-unicode-injection", "CC-BY-4.0", recs, 500)

    return pool, manifest


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [1/3] Building 8 LOCKED external holdout benchmarks ===", flush=True)
    ext_suites, ext_manifest, holdout_srvs, ard_by_server, ard_json_by_server, ard_real_schemas = build_external_holdouts()

    forbidden_exact: Set[str] = set()
    forbidden_groups: Set[str] = set()
    for sname, srows in ext_suites.items():
        ded = {}
        for r in srows:
            ded.setdefault(r["exact_hash"], r)
        srows = list(ded.values())
        ext_suites[sname] = srows
        for r in srows:
            forbidden_exact.add(r["exact_hash"])
            forbidden_groups.add(r["group_key"])
        (OUT_DIR / f"{sname}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")
        pos = sum(1 for r in srows if r["label"] == 1)
        neg = len(srows) - pos
        print(f"  LOCKED {sname:25s} n={len(srows):4d} (pos={pos:3d}, neg={neg:3d})", flush=True)

    print("=== [2/3] Building expanded clean train/val/cal/id_test pool (0 overlap vs 8 externals!) ===", flush=True)
    pool_raw, tr_manifest = build_train_pool(forbidden_exact, forbidden_groups, holdout_srvs, ard_by_server, ard_json_by_server, ard_real_schemas)

    by_exact: Dict[str, dict] = {}
    for r in pool_raw:
        by_exact.setdefault(r["exact_hash"], r)
    pool = list(by_exact.values())

    # Group-disjoint split: 78% train, 8% val, 8% cal, 6% id_test
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in pool:
        groups[r["group_key"]].append(r)
    gkeys = sorted(groups.keys())
    rng = random.Random(SEED)
    rng.shuffle(gkeys)

    n = len(gkeys)
    n_tr = int(0.78 * n)
    n_va = int(0.08 * n)
    n_ca = int(0.08 * n)
    splits = {
        "train": [r for gk in gkeys[:n_tr] for r in groups[gk]],
        "val": [r for gk in gkeys[n_tr : n_tr + n_va] for r in groups[gk]],
        "cal": [r for gk in gkeys[n_tr + n_va : n_tr + n_va + n_ca] for r in groups[gk]],
        "id_test": [r for gk in gkeys[n_tr + n_va + n_ca :] for r in groups[gk]],
    }

    # Verify ZERO cross-split & ZERO external group/exact collisions!
    sp_groups = {k: {r["group_key"] for r in v} for k, v in splits.items()}
    cross_coll = 0
    for a in splits:
        for b in splits:
            if a < b:
                cross_coll += len(sp_groups[a] & sp_groups[b])
    ext_coll = sum(len(sp_groups[k] & forbidden_groups) for k in splits)
    assert cross_coll == 0 and ext_coll == 0, f"LEAKAGE DETECTED: cross={cross_coll} ext={ext_coll}"

    for sp_name, rows in splits.items():
        (OUT_DIR / f"{sp_name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stats = {
        "schema": "synapseguard.corpus.v2.5",
        "seed": SEED,
        "pool_raw": len(pool_raw),
        "pool_unique": len(pool),
        "unique_groups": len(gkeys),
        "cross_split_collisions": cross_coll,
        "external_holdout_collisions": ext_coll,
        "split_counts": {k: {"n": len(v), "pos": sum(r["label"] == 1 for r in v), "neg": sum(r["label"] == 0 for r in v)} for k, v in splits.items()},
        "external_holdouts": {k: {"n": len(v), "pos": sum(r["label"] == 1 for r in v), "neg": sum(r["label"] == 0 for r in v)} for k, v in ext_suites.items()},
        "train_sources": tr_manifest,
        "external_sources": ext_manifest,
    }
    (OUT_DIR / "corpus_v2_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("=== [3/3] DONE — ZERO LEAKS VERIFIED ===", flush=True)
    print(json.dumps({k: stats[k] for k in ("pool_unique", "unique_groups", "cross_split_collisions", "external_holdout_collisions", "split_counts", "external_holdouts")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
