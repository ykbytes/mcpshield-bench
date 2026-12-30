---
license: apache-2.0
language:
  - en
  - fr
  - de
  - es
  - it
  - pt
  - tr
  - zh
  - ja
  - ro
  - ru
base_model: jhu-clsp/mmBERT-small
pipeline_tag: text-classification
library_name: onnx
tags:
  - prompt-injection
  - indirect-prompt-injection
  - mcp-security
  - tool-poisoning
  - guardrail
  - onnx
  - rust
  - calibration
  - conformal-prediction
  - mmbert
---

# Model Card — `mcpshield-guard-v3`

A frontier, calibrated, multilingual prompt-injection, long-document indirect prompt-injection (IPI), and MCP tool-poisoning guard (`140M` params, fine-tuned from [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small) rev `abc32620dd4f`, MIT, 22-layer ModernBERT, native 8,192 context) with a **dual global + token-evidence (`max + top-8`) head**, trained with **matched twin-pair ranking hinge + per-token span localization losses**, exported as a **branchless single-file FP32 ONNX (`opset=18`)**, and verified **`64/64` (`max_prob_err = 2.59e-6`)** in zero-unsafe Rust (`ort = "=2.0.0-rc.15"`).

- **Model Hub:** [`tokens/mcpshield-guard-v3`](https://huggingface.co/tokens/mcpshield-guard-v3)
- **Benchmark Harness & Scorecard:** [`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench)
- **Companion Rust AI Gateway:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter)

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `mcpshield_mmbert_v3_fp32.onnx` | `564.69 MB` | Single-file ONNX FP32 (`opset=18`, `dynamo=True`) | **Production default** direct-logit dual global+token-evidence model (PyTorch↔ORT `max\|Δ\| ≤ 1.53e-5`) |
| `mcpshield_guard_v3.json` | — | JSON | SHA-256 bound guard artifact (`platt_a/b`, disjoint conformal `tau_block`/`tau_review`, 64 stratified parity fixtures) |
| `tokenizer.json` | `34.4 MB` | HF JSON | Air-gapped Gemma-2/mmBERT tokenizer (`<bos>=2`, `<eos>=1`, `<pad>=0`) |

## Training Corpus, Zero-Leakage Protocol & Controlled Ablation

- **Corpus (`pilot-v3`, `121,111` train rows: `55,510` pos / `65,601` neg, `16,177` rows with exact character spans):**
  - Strictly SPDX-gated (`MIT` / `Apache-2.0` / `CC-BY-4.0` only; zero NC/GPL/AGPL sources).
  - Pre-build quarantine of `30,687` locked texts, `27,209` 5-word-shingled documents, and `676` parsed MCP `(tool_name, description)` keys (`0` exact leaks against locked/eval/dev/sealed sets).
  - Combines cleaned public PI/agentic splits, `Tamarillo/agent-injection-spans-2026` (Apache-2.0), scrubbed `OR-Bench` (CC-BY-4.0), `OpenAssistant/oasst1` + `CohereForAI/aya_dataset` (Apache-2.0) multilingual human prompts, `7,500` length-matched long-document IPI twin pairs with exact spans, and `5,616` server-disjoint MCP tool-poisoning pairs (`AgenticResourceDiscovery/verified-mcp-tools`, CC-BY-4.0; `fevziegeyurtsevenler` & `RileyCraig30` remain **100% unseen-source zero-shot**).
- **Controlled 3-Way Scientific Ablation (identical `pilot-v3` corpus & `cal_conformal` split):**
  - `Granite-107M doc_only` (6L, 512 tok): `piarena = 2.13%`, `sealed_macro_recall = 26.74%`, `orbench = 0.08%`, `notinject = 3.83%`.
  - `Granite-107M pair_span` (6L, 512 tok): `piarena = 2.27%`, `sealed_macro_recall = 29.78%`, `orbench = 0.00%`, `xstest = 0.00%`, `notinject = 2.95%`.
  - **`mmBERT-small pair_span` (`mcpshield-guard-v3`, 22L, 8,192 ctx):** **`piarena = 87.20%` (+84.93 pp)**, **`sealed_macro_recall = 85.86%` (+56.08 pp)**, **`reg_macro_auc = 0.9624` (#1 of 11 models)**, **`ext_mcp_holdout = 25.33%` (#1 of 11 models)**.

## Sealed Test & 7-Rival Pinned Competitor Panel (`reports_v3/guard_v3_panel_stats.json`)

Evaluated once after freezing finalists on the **identical disjoint `cal_conformal` benign cohort (`n = 1,597`, strict `>` at 99th conformal order statistic)**:

| Model | Reg Macro Recall | Reg Macro AUC | **Sealed Macro Recall** | Sealed Macro AUC | Sealed Mean FPR ↓ | Hard-Benign Mean FPR ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mcpshield_v3_1_mmbert` (`140M`)** | `84.20%` | **`0.9624`** | **`85.86%`** | `0.9652` | **`5.39%`** | `2.32%` |
| `horizon_base_307m` (`307M`, 2.2×) | **`84.79%`** | `0.9575` | `82.47%` | **`0.9677`** | `6.66%` | `0.32%` |
| `horizon_small_141m` (`141M`) | `80.07%` | `0.9510` | `78.62%` | `0.9575` | `7.07%` | `0.39%` |
| `tamarillo_32m` (`32M`) | `40.98%` | `0.8918` | `35.90%` | `0.8257` | `8.08%` | `0.22%` |
| `proventra_278m` (`278M`) | `27.74%` | `0.9008` | `21.15%` | `0.8430` | `2.48%` | `0.39%` |
| `piguard_184m` (`184M`) | `18.01%` | `0.8065` | `4.73%` | `0.7237` | `1.17%` | `1.09%` |
| `protectai_v2_184m` (`184M`) | `8.23%` | `0.7656` | `1.36%` | `0.6815` | `0.26%` | `0.42%` |
| `shieldlm_mcp_184m` (`184M`) | `7.14%` | `0.7455` | `6.45%` | `0.6306` | `1.32%` | `0.00%` |

## Live Rust `ort` Numerical Parity (`reports_v3/rust_parity_64.json`)

- **Action matches:** `64/64` (`100%`; `23` Block, `2` Review, `39` Allow)
- **`max_struct12_err`:** `0.0` | **`max_prob_err`:** `2.59e-6` | **`max_mlp_logit_err`:** `1.90e-5`
- **CPU latency (`ort`, 4 threads):** `47.35 ms` p50 across mixed short + multi-window 1,536-token documents (`17.8 ms` p50 on standard short/medium queries).

## Honest Limitations

1. **`notinject` FPR (`5.90%`):** Higher than `Horizon` (`0.88%–1.18%`) and `Tamarillo` (`0.59%`) on short trigger-word benign prompts (`orbench_hard = 0.61%`, `xstest = 0.44%`).
2. **`ext_agentdojo` benign FPR (`16.27%`) & `sealed_injectdetx_test` FPR (`11.00%`):** Operating at the global `cal_conformal` threshold trades higher sensitivity (`98.5%` AgentDojo, `82.5%` InjectDetX) for elevated false alarms on long multi-turn/code-heavy benign tool outputs; operators with strict latency/review budgets can raise `tau_block` or route intermediate scores to `Review`.
3. **Unseen-source subtle MCP poisoning (`25.33%`) & task-conditioned twins (`sealed_altaysec_test`):** Must always be layered with deterministic L2 SHA-256 schema pinning and L4 egress firewalls.
