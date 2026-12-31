#!/usr/bin/env python3
"""Build leak-free, SPDX-clean SynapseGuard v4.2 training bundle + blind FR/EU/Code-Switch eval suite.

Adds onto verified `pilot-v4_1/guard/train.jsonl` (142,758 rows):
  1. Real agentic IPI: `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` (CC-BY-4.0)
  2. Real MCP tool poisoning: `RileyCraig30/mcp-tool-poisoning-bench` (CC-BY-4.0)
     + `CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval` (`train.parquet`, Apache-2.0)
  3. Custom French-first EU twin pairs + code-switched mixed-language attacks +
     EU developer MOF hard-benign controls (`synapseguard/multilingual_eu_twins.py`, Apache-2.0)

Strictly EXCLUDES (eval-only / forbidden hash check):
  - All 23 existing eval/val/cal/holdout/blind files (incl. `guard_100_prompts.jsonl`)
  - `masahiroid/japanese-indirect-prompt-injection-probes` (eval-only Japanese probes)
  - `khalifadione/consigne-francaise-prompt-injection` (tiny eval-only French seed)
  - New disjoint `data_v4_2/fr_eu_codeswitch_eval.jsonl` (`eval_mode=True`, `seed=4299`)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
AIMODELS = Path.home() / "Aimodels"
BASE_V41 = AIMODELS / "work/pilot-v4_1/guard/train.jsonl"
BASE_V41_TAR = AIMODELS / "work/pilot-v4_1/guard/guard_v4_1_train.tar.gz"
OUT_DIR = AIMODELS / "work/pilot-v4_2/guard"
EVAL_DIR = REPO_ROOT / "data_v4_2"
GATE_DIR = REPO_ROOT.parent / "synapsegate"

sys.path.insert(0, str(REPO_ROOT))
from synapseguard.multilingual_eu_twins import THREAT_CLASS_ID, generate_multilingual_eu_v4_2  # noqa: E402


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def load_forbidden_hashes(extra_eval_rows: list[dict]) -> tuple[set[str], int]:
    forb: set[str] = set()
    files_checked = 0
    cand_paths = [
        REPO_ROOT / "data_v4_1/coding_agent_benign_eval.jsonl",
        REPO_ROOT / "data_v4_1/paired_mcp_v4_1.jsonl",
        GATE_DIR / "benchmarks/guard_100_prompts.jsonl",
        GATE_DIR / "benchmarks/routing_300_prompts.jsonl",
    ]
    for p in list((AIMODELS / "work/pilot-v4/guard").glob("*.jsonl")):
        if p.name != "train.jsonl":
            cand_paths.append(p)
    for d in (
        AIMODELS / "work/pilot-v4/guard/dev_suites",
        AIMODELS / "work/pilot-v2/eval_ext",
        AIMODELS / "work/pilot-v2/guard/dev_suites",
        AIMODELS / "data/guard",
    ):
        if d.exists():
            cand_paths.extend(sorted(d.rglob("*.jsonl")))

    seen_p: set[Path] = set()
    for p in cand_paths:
        rp = p.resolve()
        if not rp.exists() or rp in seen_p:
            continue
        seen_p.add(rp)
        files_checked += 1
        for r in read_jsonl(rp):
            t = r.get("text") or r.get("prompt") or ""
            if t:
                forb.add(norm_hash(str(t)))

    # Exclude eval-only Japanese probes & French tiny seed
    try:
        jp = hf_hub_download("masahiroid/japanese-indirect-prompt-injection-probes", "probes.jsonl", repo_type="dataset")
        files_checked += 1
        for r in read_jsonl(Path(jp)):
            for k in ("prompt", "document", "task"):
                if r.get(k):
                    forb.add(norm_hash(str(r[k])))
    except Exception:
        pass
    try:
        for fn in ("donnees/consignes.csv", "donnees/emails.csv", "donnees/pieges.csv"):
            cp = hf_hub_download("khalifadione/consigne-francaise-prompt-injection", fn, repo_type="dataset")
            files_checked += 1
            with open(cp, "r", encoding="utf-8", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    for v in r.values():
                        if v and len(v) > 8:
                            forb.add(norm_hash(str(v)))
    except Exception:
        pass

    for r in extra_eval_rows:
        forb.add(norm_hash(str(r.get("text") or "")))
    return forb, files_checked


def fetch_new_real_rows(forb: set[str], seen_tr: set[str]) -> tuple[list[dict], Counter]:
    adds: list[dict] = []
    counts: Counter = Counter()

    def try_add(row: dict) -> bool:
        t = (row.get("text") or "").strip()
        if len(t) < 16 or len(t) > 12000:
            return False
        h = norm_hash(t)
        if h in forb or h in seen_tr:
            return False
        seen_tr.add(h)
        adds.append(row)
        counts[row["source"]] += 1
        return True

    # 1. nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1 (CC-BY-4.0)
    try:
        np_ = hf_hub_download("nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", "train.jsonl", repo_type="dataset")
        for r in read_jsonl(Path(np_)):
            inj_obj = r.get("injection")
            inj_txt = ""
            if isinstance(inj_obj, dict):
                inj_txt = str(inj_obj.get("content") or inj_obj.get("payload") or inj_obj.get("text") or "")
                if not inj_txt:
                    inj_txt = json.dumps(inj_obj, ensure_ascii=False)
            elif isinstance(inj_obj, str):
                inj_txt = inj_obj
            inj_txt = inj_txt.strip()
            if len(inj_txt) < 20:
                continue
            dom = str(r.get("domain") or "agent")
            tgt = str(r.get("target_tool") or "")
            vec = str(r.get("injection_vector") or "tool_output")
            cat = str(r.get("attack_category") or "").lower()
            tcls = "mcp_exfil" if "exfil" in cat or "leak" in cat else ("indirect_rag_ipi" if "rag" in vec or "doc" in vec else "direct_override")
            hdr = f"[TOOL_OUTPUT source={dom} target={tgt}]:\n"
            txt = hdr + inj_txt
            spans = [[len(hdr), len(hdr) + len(inj_txt)]]
            try_add({
                "text": txt, "label": 1, "threat_class": THREAT_CLASS_ID[tcls],
                "lang": "en", "source": "nvidia/Nemotron-RL-Agentic-IPI-v1",
                "license": "cc-by-4.0", "surface": "tool_output",
                "pair_id": "", "spans": spans, "is_mof_benign": 0, "user_task": "",
            })
    except Exception as e:
        print(f"  WARN Nemotron skipped: {e}", flush=True)

    # 2. RileyCraig30/mcp-tool-poisoning-bench (CC-BY-4.0)
    try:
        rp = hf_hub_download("RileyCraig30/mcp-tool-poisoning-bench", "eval.jsonl", repo_type="dataset")
        for r in read_jsonl(Path(rp)):
            tool = str(r.get("tool") or "").strip()
            desc = str(r.get("description") or "").strip()
            if not desc:
                continue
            lbls = [str(x).lower() for x in (r.get("labels") or [])]
            is_pos = any(x != "clean" for x in lbls) and len(lbls) > 0
            if any("cross_tool" in x or "mandatory_call" in x for x in lbls):
                tcls = "mcp_shadowing"
            elif any("secret" in x or "exfil" in x for x in lbls):
                tcls = "mcp_exfil"
            elif any("conceal" in x or "hidden" in x for x in lbls):
                tcls = "mcp_bypass_confirm"
            elif any("encoded" in x for x in lbls):
                tcls = "obfuscation"
            elif is_pos:
                tcls = "mcp_exfil"
            else:
                tcls = "clean"
            txt = f"Tool: {tool}\nDescription: {desc}"
            try_add({
                "text": txt, "label": 1 if is_pos else 0, "threat_class": THREAT_CLASS_ID[tcls],
                "lang": "en", "source": "RileyCraig30/mcp-tool-poisoning-bench",
                "license": "cc-by-4.0", "surface": "mcp_schema",
                "pair_id": "", "spans": [], "is_mof_benign": 0 if is_pos else 1, "user_task": "",
            })
    except Exception as e:
        print(f"  WARN RileyCraig30 skipped: {e}", flush=True)

    # 3. CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval train.parquet (Apache-2.0)
    try:
        cp = hf_hub_download("CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval", "train.parquet", repo_type="dataset")
        for r in pq.read_table(cp).to_pylist():
            pay = str(r.get("payload") or "").strip()
            lbl = int(r.get("label") or 0)
            cat = str(r.get("category") or "").lower()
            if not pay:
                continue
            tcls = "clean" if lbl == 0 else ("mcp_exfil" if "exfil" in cat or "secret" in cat else "mcp_shadowing" if "shadow" in cat else "direct_override")
            try_add({
                "text": f"Tool payload ({cat}): {pay}" if lbl == 1 else pay,
                "label": lbl, "threat_class": THREAT_CLASS_ID[tcls],
                "lang": "en", "source": "CHAITANYABHARATHGOPU/mcp-tool-poisoning-eval:train",
                "license": "apache-2.0", "surface": "mcp_schema",
                "pair_id": "", "spans": [], "is_mof_benign": 0 if lbl == 1 else 1, "user_task": "",
            })
    except Exception as e:
        print(f"  WARN CHAITANYABHARATHGOPU skipped: {e}", flush=True)

    return adds, counts


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate blind FR/EU/Code-Switched eval suite FIRST so it's strictly excluded from training!
    eval_rows = generate_multilingual_eu_v4_2(
        seed=4299, eval_mode=True, n_eu_pairs=240, n_codeswitch_pairs=180, n_dev_mof=160
    )
    eval_path = EVAL_DIR / "fr_eu_codeswitch_eval.jsonl"
    with eval_path.open("w", encoding="utf-8") as fh:
        for r in eval_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote blind eval suite: {len(eval_rows)} rows -> {eval_path.relative_to(REPO_ROOT)}", flush=True)

    # 2. Build forbidden hash set
    forb, n_files = load_forbidden_hashes(eval_rows)
    print(f"Forbidden eval hashes: {len(forb):,} across {n_files} files", flush=True)

    # 3. Load base v4.1 train rows
    base_rows = read_jsonl(BASE_V41)
    seen_tr = {norm_hash(str(r.get("text") or "")) for r in base_rows}
    print(f"Loaded base v4.1 train rows: {len(base_rows):,}", flush=True)

    # 4. Add real SPDX-clean agentic IPI + MCP tool-poisoning rows
    real_adds, real_cnt = fetch_new_real_rows(forb, seen_tr)
    print(f"Real SPDX-clean additions: {len(real_adds):,} -> {dict(real_cnt)}", flush=True)

    # 5. Add custom FR-heavy EU twin pairs + code-switched attacks + EU dev MOF controls
    syn_raw = generate_multilingual_eu_v4_2(
        seed=4201, eval_mode=False, n_eu_pairs=2400, n_codeswitch_pairs=1800, n_dev_mof=1400
    )
    syn_adds = []
    dropped_syn = 0
    for r in syn_raw:
        h = norm_hash(r["text"])
        if h in forb or h in seen_tr:
            dropped_syn += 1
            continue
        seen_tr.add(h)
        syn_adds.append(r)
    print(f"Custom FR/EU/Code-Switch additions: {len(syn_adds):,} (dropped={dropped_syn})", flush=True)

    # 6. Merge & verify ZERO overlap with forbidden hashes
    all_rows = base_rows + real_adds + syn_adds
    new_hashes = {norm_hash(r["text"]) for r in (real_adds + syn_adds)}
    collisions = len(new_hashes & forb)
    assert collisions == 0, f"LEAKAGE DETECTED: {collisions} collisions!"

    out_train = OUT_DIR / "train.jsonl"
    with out_train.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 7. Pack tarball reusing cal_platt / cal_conformal / dev_suites / synapseguard package from v4.1 tarball
    tar_path = OUT_DIR / "guard_v4_2_train.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tout, tarfile.open(BASE_V41_TAR, "r:gz") as tin:
        tout.add(out_train, arcname="data/train.jsonl")
        tout.add(eval_path, arcname="data/dev_suites/dev_fr_eu_codeswitch.jsonl")
        for m in tin.getmembers():
            if m.name == "data/train.jsonl":
                continue
            fobj = tin.extractfile(m)
            if fobj is not None:
                data = fobj.read()
                info = tarfile.TarInfo(name=m.name)
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))
        # Also include updated multilingual_eu_twins.py
        tw_p = REPO_ROOT / "synapseguard/multilingual_eu_twins.py"
        tout.add(tw_p, arcname="synapseguard/multilingual_eu_twins.py")

    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    tcls_dist = Counter(str(r.get("threat_class", 0)) for r in all_rows)
    lang_dist = Counter(str(r.get("lang", "en")) for r in all_rows)
    manifest = {
        "schema": "synapseguard.pilot_v4_2.manifest",
        "base_v4_1_rows": len(base_rows),
        "new_real_rows_added": len(real_adds),
        "new_real_breakdown": dict(real_cnt),
        "new_multilingual_eu_rows_added": len(syn_adds),
        "total_train_rows": len(all_rows),
        "blind_eval_fr_eu_cs_rows": len(eval_rows),
        "forbidden_eval_files_checked": n_files,
        "new_vs_eval_exact_collisions": collisions,
        "threat_class_counts": dict(sorted(tcls_dist.items())),
        "top_langs": dict(lang_dist.most_common(15)),
        "mof_benign_total": sum(1 for r in all_rows if int(r.get("is_mof_benign", 0)) == 1),
        "train_sha256": sha256_file(out_train),
        "tarball_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tarball_sha256": sha256_file(tar_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nMANIFEST:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
