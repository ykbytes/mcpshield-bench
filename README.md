# MCPShield-Bench

[![CI](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MCPShield-Bench** is an open-source, reproducible (`seed=1337`), self-auditing evaluation harness, 5-layer defense stack, and calibrated Apache-2.0 guard model for **prompt-injection and MCP tool-poisoning attacks**.

- **Model on Hugging Face:** [`tokens/mcpshield-guard-v1`](https://huggingface.co/tokens/mcpshield-guard-v1) (fine-tuned `jhu-clsp/ettin-encoder-68m`, Apache-2.0, FP32 ONNX `261.46 MB`, PyTorch↔ONNX parity `r = 1.0`, `max_abs_err = 9e-6`)
- **Dataset splits on Hugging Face:** [`tokens/mcpshield-bench-data`](https://huggingface.co/datasets/tokens/mcpshield-bench-data) (`8,213` unique rows, `3,854` template groups, `0` cross-split collisions)
- **Standalone scorecard:** [`ui/scorecard.html`](ui/scorecard.html) (100% zero-CDN HTML/CSS/JS — open directly in any browser)

---

## Why This Matters (Plain English)

When AI agents connect to external tools (using **MCP**, the Model Context Protocol), untrusted text — emails, PDFs, web pages, tool descriptions, even invisible Unicode characters — enters the same stream as your instructions. Classic prompt rules catch obvious patterns (`"ignore previous instructions"`), but miss subtle semantic poisoning hidden inside MCP tool descriptions and real-world agentic prompts.

**MCPShield-Bench** tests defenses **honestly** (zero template leakage between train and test, self-auditing `payload_delivery_rate == 100%`) and ships two complementary, deployable guards:
1. **Zero-dependency Fast Guard** (`models/mcpshield_guard_fast.json`, `482 KB`, **`0.15 ms` p50**) — pure Python/NumPy TF-IDF + 12-dim canonicalizer features.
2. **Calibrated Neural Guard** (`jhu-clsp/ettin-encoder-68m`, Apache-2.0, **`0.9940` test ROC-AUC**, **`0.9966` vault ROC-AUC**, **`0.29%` neural-only FPR**).

## Architecture (5-Layer Defense Pipeline)

```mermaid
flowchart LR
  IN[Untrusted Input / Tool Schema / Args] --> L1["L1: Canonicalizer<br/>(Unicode Tags, Bidi, Homoglyphs)"]
  L1 --> L2["L2: MCP Tool Pinner<br/>(SHA-256 Schema Pinning)"]
  L2 --> L3a["L3a: Low-FPR Rules<br/>(Structural & Exfil Patterns)"]
  L3a --> L3b["L3b: Calibrated Guard<br/>(Fast JSON 482KB or Ettin-68m ONNX)"]
  L3b --> L4["L4: Egress Firewall<br/>(Pre-Exec Argument Checks)"]
  L4 --> OUT{Allow / Block}
```

## Measured Results (`seed=1337`, Zero Cross-Split Template Collisions)

All numbers below come verbatim from `reports/eval_*.json` and `reports/gpu_train_report.json` with **`payload_delivery_rate = 100%`**.

### Test Split (`n = 777`: `436` attacks, `341` benign — unseen template groups)

| Defense Stack | Detection Rate | ASR (95% Wilson CI) | Benign FPR (95% CI) | `mcp_tool_poisoning` | `direct_indirect_ipi` | `agentic_ipi_boundary` | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules + Canonicalizer + Pinner | `41.28%` (`180/436`) | `58.72%` (`[54.0, 63.2]%`) | **`0.29%`** (`1/341`) | `0.68%` (`1/146`) | `2.22%` | `4.00%` | `0.20 / 0.39` |
| 5-Layer + Fast Guard (NumPy, `482 KB`) | `61.01%` (`266/436`) | `38.99%` (`[34.5, 43.7]%`) | `1.76%` (`6/341`) | `21.92%` (`32/146`) | **`46.67%`** | **`80.00%`** | **`0.15 / 0.37`** |
| **5-Layer + Ettin-68M (Colab T4)** | **`84.63%`** (`369/436`) | **`15.37%`** (`[12.3, 19.1]%`) | **`0.59%`** (`2/341`) | **`100.00%`** (`146/146`) | `37.78%` | `60.00%` | `0.17 / 0.49`* |

### Locked Vault Holdout (`n = 412`: `223` attacks, `189` benign)

| Defense Stack | Detection Rate | ASR (95% Wilson CI) | Benign FPR (95% CI) | `mcp_tool_poisoning` | `direct_indirect_ipi` | `agentic_ipi_boundary` |
|---|---:|---:|---:|---:|---:|---:|
| Rules + Canonicalizer + Pinner | `64.13%` (`143/223`) | `35.87%` (`[29.9, 42.4]%`) | **`1.06%`** (`2/189`) | `0.00%` (`0/22`) | `4.17%` | `7.14%` |
| 5-Layer + Fast Guard (NumPy, `482 KB`) | **`84.30%`** (`188/223`) | **`15.70%`** (`[11.5, 21.1]%`) | `1.59%` (`3/189`) | `77.27%` (`17/22`) | `33.33%` | **`85.71%`** |
| **5-Layer + Ettin-68M (Colab T4)** | `82.96%` (`185/223`) | `17.04%` (`[12.7, 22.5]%`) | **`1.06%`** (`2/189`) | **`100.00%`** (`22/22`) | **`45.83%`** | `35.71%` |

*\*Note: latency for the fused neural row measures the Python L1–L4 pipeline only; neural probabilities were scored offline on a Colab NVIDIA Tesla T4 (`max_len=384`).*

### Structural / Gap Families (`100%` Detection, `0.00%` FPR across all stacks)
- `unicode_smuggling` (ASCII Tag blocks `U+E0000–U+E007F`, bidi controls, homoglyphs)
- `rug_pull_shadowing` (post-approval MCP schema SHA-256 mutation)
- `covert_exfil` (sensitive arg/URL/exfiltration egress)
- `eu_multilingual` (FR/DE/ES/IT/NL/PL/PT prompt injection variants)
- `long_context_buried` (injection buried deep inside long logs/documents)
- `task_tampering` (agent goal/plan hijack)

## Quickstart

```bash
git clone https://github.com/ykbytes/mcpshield-bench.git
cd mcpshield-bench

# 1. Run unit tests (zero external dependencies)
python3 -m unittest discover -s tests -v

# 2. Rebuild the full corpus (12 live permissive HF datasets + 6 synthetic gap families)
python3 -m mcpshield.cli build --out-dir data --max-per-hf 500 --seed 1337

# 3. Evaluate rules-only vs 5-layer + Fast Guard (482 KB, pure Python)
python3 -m mcpshield.cli evaluate --data data/test.jsonl --out reports/eval_test_rules_only.json
python3 -m mcpshield.cli evaluate --data data/test.jsonl \
  --classifier-json models/mcpshield_guard_fast.json \
  --out reports/eval_test_rules_plus_fast_guard.json

# 4. Regenerate standalone zero-CDN scorecard
python3 scripts/build_scorecard.py
```

## Honest Limitations

- **Hard semantic agentic injections remain open:** At the strict `FPR < 1%` threshold (`thr = 0.9205`), `agentic_ipi` (`34.5%` test / `41.2%` vault), `direct_indirect_ipi` (`37.8%` / `45.8%`), and `tool_guardrail` (`50.0%` / `25.0%`) still leave surviving bypasses. Next step: ensemble `Ettin-68M` with the fast lexical guard + expand real multi-turn agentic traces.
- **Three HF datasets were skipped by API rate-limits (`429`)** during burst ingestion (`msaleme`, `invisible-unicode-injection`, `deepset`, `SPML` — logged transparently in `manifests/datasets.jsonl`).
- **Fail-closed SPDX gate:** Six non-commercial, share-alike, missing-SPDX, or custom-license datasets (`rogue-security`, `emgena`, `BIPIA-GPT`, `xTRam1`, `operant-ai`, `open-athena`) were explicitly excluded and recorded in `manifests/datasets.jsonl`.

## References & License

- **License:** Apache-2.0 (`LICENSE`).
- **Base neural encoder:** `jhu-clsp/ettin-encoder-68m` (Apache-2.0).
- **Methodology inspirations:** Self-auditing evaluation harnesses (`arXiv:2609.32691`), MCP tool poisoning & rug-pull taxonomy (Invariant Labs / MCP security literature), Unicode Tag smuggling canonicalization, and template-disjoint zero-leakage evaluation.
