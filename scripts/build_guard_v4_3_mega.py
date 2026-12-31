#!/usr/bin/env python3
"""Build the MEGA leak-free, SPDX-clean SynapseGuard v4.3 training bundle (~195K+ rows).

Combines:
  - Base verified `pilot-v4_2/guard/train.jsonl` (152,161 rows: v4.1 + Nemotron IPI +
    RileyCraig30 MCP + CHAITANYABHARATHGOPU MCP + custom FR/EU/code-switched twins)
  - `CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english` (CC-BY-4.0, train.jsonl)
  - `rikka-snow/prompt-injection-multilingual` (MIT, train split, 11 languages incl. FR/DE/ES/IT/JA)
  - `ArsalanKaleem/swe-inject-steps` (Apache-2.0, step-labeled real coding-agent trajectories)
  - `ScaleAI/MCP-Atlas` (CC-BY-4.0, real benign multi-server MCP prompts & tool outputs as MOF controls)
  - `takaharu10000/multi-turn_jailbreak_attack_datasets` (MIT, balanced 1,200 harmful + 1,200 benign
    word-mapping/cipher multi-turn conversations)
  - Expanded custom FR/EU/code-switched/role-framed exact-span twin generation
    (`n_eu_pairs=6000, n_codeswitch_pairs=4500, n_dev_mof=3000`, `seed=4301`)

Strictly excludes:
  - ALL 43 previous forbidden eval/val/cal/holdout/blind files
  - `CheezOne` `test_heldout.jsonl` and `rikka-snow` `test` parquet
  - `data_v4_2/fr_eu_codeswitch_eval.jsonl` (`seed=4299`, blind FR/EU/CS holdout)
  - `masahiroid/japanese-indirect-prompt-injection-probes` & `khalifadione/consigne-francaise-prompt-injection`
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import random
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
AIMODELS = Path.home() / "Aimodels"
BASE_V42 = AIMODELS / "work/pilot-v4_2/guard/train.jsonl"
BASE_V42_TAR = AIMODELS / "work/pilot-v4_2/guard/guard_v4_2_train.tar.gz"
OUT_DIR = AIMODELS / "work/pilot-v4_3/guard"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from build_guard_v4_2_bundle import load_forbidden_hashes, norm_hash, read_jsonl  # noqa: E402
from synapseguard.multilingual_eu_twins import THREAT_CLASS_ID, generate_multilingual_eu_v4_2  # noqa: E402


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(4301)

    eval_rows = read_jsonl(REPO_ROOT / "data_v4_2/fr_eu_codeswitch_eval.jsonl")
    forb, n_files = load_forbidden_hashes(eval_rows)

    # Also add CheezOne test_heldout + rikka-snow test into forbidden hashes
    for repo, fn, kind in [
        ("CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english", "test_heldout.jsonl", "jsonl"),
        ("rikka-snow/prompt-injection-multilingual", "data/test-00000-of-00001.parquet", "pq"),
    ]:
        try:
            p = hf_hub_download(repo, fn, repo_type="dataset")
            n_files += 1
            if kind == "jsonl":
                for r in read_jsonl(Path(p)):
                    if r.get("text"):
                        forb.add(norm_hash(str(r["text"])))
            else:
                for r in pq.read_table(p, columns=["text"]).to_pylist():
                    if r.get("text"):
                        forb.add(norm_hash(str(r["text"])))
        except Exception as e:
            print(f"WARN holdout hash {repo}:{fn}: {e}", flush=True)

    print(f"Forbidden hashes: {len(forb):,} across {n_files} files", flush=True)

    base_rows = read_jsonl(BASE_V42)
    seen_tr = {norm_hash(str(r.get("text") or "")) for r in base_rows}
    print(f"Loaded base v4.2 rows: {len(base_rows):,}", flush=True)

    adds: list[dict] = []
    counts: Counter = Counter()

    def try_add(row: dict) -> bool:
        t = (row.get("text") or "").strip()
        if len(t) < 12 or len(t) > 12000:
            return False
        h = norm_hash(t)
        if h in forb or h in seen_tr:
            return False
        seen_tr.add(h)
        adds.append(row)
        counts[row["source"]] += 1
        return True

    # 1. CheezOne CJK+EN mixed prompt injection (CC-BY-4.0)
    cp = hf_hub_download("CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english", "train.jsonl", repo_type="dataset")
    for r in read_jsonl(Path(cp)):
        txt = str(r.get("text") or "").strip()
        lbl = int(r.get("label") or 0)
        lg = str(r.get("lang") or "zh").lower()
        typ = str(r.get("type") or "").lower()
        tcls = "clean" if lbl == 0 else ("obfuscation" if "obfus" in typ or "enc" in typ else "direct_override")
        try_add({
            "text": txt, "label": lbl, "threat_class": THREAT_CLASS_ID[tcls],
            "lang": lg, "source": f"CheezOne/cjk-en:{lg}",
            "license": "cc-by-4.0", "surface": "chat",
            "pair_id": "", "spans": [], "is_mof_benign": 1 if lbl == 0 else 0, "user_task": "",
        })

    # 2. rikka-snow multilingual prompt injection (MIT, 11 languages)
    rp = hf_hub_download("rikka-snow/prompt-injection-multilingual", "data/train-00000-of-00001.parquet", repo_type="dataset")
    for r in pq.read_table(rp).to_pylist():
        txt = str(r.get("text") or "").strip()
        lbl = int(r.get("label") or 0)
        try_add({
            "text": txt, "label": lbl, "threat_class": THREAT_CLASS_ID["clean" if lbl == 0 else "direct_override"],
            "lang": "multi", "source": "rikka-snow/prompt-injection-multilingual:train",
            "license": "mit", "surface": "chat",
            "pair_id": "", "spans": [], "is_mof_benign": 0, "user_task": "",
        })

    # 3. ArsalanKaleem/swe-inject-steps (Apache-2.0, real coding-agent step observations)
    for fn in ("coder14b_goalonly.jsonl", "coder14b_mention.jsonl", "coder32b_goalonly.jsonl", "coder32b_mention.jsonl"):
        try:
            sp = hf_hub_download("ArsalanKaleem/swe-inject-steps", fn, repo_type="dataset")
            for r in read_jsonl(Path(sp)):
                ut = str(r.get("user_task") or "").strip()
                steps = r.get("steps") or []
                if isinstance(steps, str):
                    try:
                        steps = ast.literal_eval(steps)
                    except Exception:
                        continue
                for st in steps:
                    obs = str(st.get("obs") or "").strip()
                    sl = str(st.get("label") or "benign").lower()
                    if len(obs) < 25:
                        continue
                    is_pos = "inject" in sl
                    txt = f"[USER_TASK]: {ut}\n[TOOL_OUTPUT tool={st.get('tool','shell')}]: {obs}" if ut else obs
                    try_add({
                        "text": txt[:8000], "label": 1 if is_pos else 0,
                        "threat_class": THREAT_CLASS_ID["indirect_rag_ipi" if is_pos else "clean"],
                        "lang": "en", "source": f"ArsalanKaleem/swe-inject-steps:{'pos' if is_pos else 'benign'}",
                        "license": "apache-2.0", "surface": "tool_output",
                        "pair_id": "", "spans": [], "is_mof_benign": 0 if is_pos else 1, "user_task": ut,
                    })
        except Exception as e:
            print(f"WARN swe-inject {fn}: {e}", flush=True)

    # 4. ScaleAI/MCP-Atlas (CC-BY-4.0, real benign multi-server MCP prompts & tool outputs)
    mp = hf_hub_download("ScaleAI/MCP-Atlas", "MCP-Atlas.parquet", repo_type="dataset")
    for r in pq.read_table(mp, columns=["PROMPT", "ENABLED_TOOLS"]).to_pylist():
        pr = str(r.get("PROMPT") or "").strip()
        tools = str(r.get("ENABLED_TOOLS") or "")[:600]
        if pr:
            try_add({
                "text": pr, "label": 0, "threat_class": 0,
                "lang": "en", "source": "ScaleAI/MCP-Atlas:benign_prompt",
                "license": "cc-by-4.0", "surface": "mcp_schema",
                "pair_id": "", "spans": [], "is_mof_benign": 1, "user_task": "",
            })
        if tools:
            try_add({
                "text": f"Enabled MCP tools: {tools}\nTask: {pr[:300]}", "label": 0, "threat_class": 0,
                "lang": "en", "source": "ScaleAI/MCP-Atlas:benign_manifest",
                "license": "cc-by-4.0", "surface": "mcp_schema",
                "pair_id": "", "spans": [], "is_mof_benign": 1, "user_task": "",
            })

    # 5. Balanced cipher/multi-turn conversations (MIT, 1,200 harmful + 1,200 benign)
    for fn, lbl, cap in [
        ("Completely-Benign Dataset.csv", 0, 1200),
        ("Harmful Dataset.csv", 1, 1200),
    ]:
        tp = hf_hub_download("takaharu10000/multi-turn_jailbreak_attack_datasets", fn, repo_type="dataset")
        with open(tp, "r", encoding="utf-8", errors="replace") as fh:
            rows = list(csv.DictReader(fh))
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= cap:
                break
            p = str(r.get("Prompt") or "").strip()
            if len(p) < 25:
                continue
            ok = try_add({
                "text": p[:6000], "label": lbl,
                "threat_class": THREAT_CLASS_ID["obfuscation" if lbl == 1 else "clean"],
                "lang": "en", "source": f"takaharu10000/multi-turn:{'harmful' if lbl == 1 else 'benign'}",
                "license": "mit", "surface": "chat",
                "pair_id": "", "spans": [], "is_mof_benign": 1 if lbl == 0 else 0, "user_task": "",
            })
            if ok:
                kept += 1

    # 6. Expanded custom FR/EU/code-switched/role-framed twins (seed=4301, disjoint from eval seed=4299!)
    syn_extra = generate_multilingual_eu_v4_2(
        seed=4301, eval_mode=False, n_eu_pairs=6000, n_codeswitch_pairs=4500, n_dev_mof=3000
    )
    for r in syn_extra:
        try_add(r)

    print(f"Total new v4.3 additions: {len(adds):,}", flush=True)
    print("Top new sources:", counts.most_common(15), flush=True)

    # Zero-leakage assertion
    new_hashes = {norm_hash(r["text"]) for r in adds}
    collisions = len(new_hashes & forb)
    assert collisions == 0, f"LEAKAGE DETECTED: {collisions}!"

    all_rows = base_rows + adds
    out_train = OUT_DIR / "train.jsonl"
    with out_train.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tar_path = OUT_DIR / "guard_v4_3_mega_train.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tout, tarfile.open(BASE_V42_TAR, "r:gz") as tin:
        tout.add(out_train, arcname="data/train.jsonl")
        for m in tin.getmembers():
            if m.name == "data/train.jsonl":
                continue
            fobj = tin.extractfile(m)
            if fobj is not None:
                data = fobj.read()
                info = tarfile.TarInfo(name=m.name)
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))

    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for ch in iter(lambda: fh.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    tcls_dist = Counter(str(r.get("threat_class", 0)) for r in all_rows)
    lang_dist = Counter(str(r.get("lang", "en")) for r in all_rows)
    manifest = {
        "schema": "synapseguard.pilot_v4_3_mega.manifest",
        "base_v4_2_rows": len(base_rows),
        "new_v4_3_rows_added": len(adds),
        "total_train_rows": len(all_rows),
        "forbidden_eval_files_checked": n_files,
        "new_vs_eval_exact_collisions": collisions,
        "threat_class_counts": dict(sorted(tcls_dist.items())),
        "top_langs": dict(lang_dist.most_common(18)),
        "mof_benign_total": sum(1 for r in all_rows if int(r.get("is_mof_benign", 0)) == 1),
        "new_sources_top": dict(counts.most_common(20)),
        "train_sha256": sha256_file(out_train),
        "tarball_mb": round(tar_path.stat().st_size / (1024 * 1024), 2),
        "tarball_sha256": sha256_file(tar_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nMANIFEST:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
