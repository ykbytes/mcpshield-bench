---
license: apache-2.0
language:
  - en
  - fr
  - de
  - es
  - it
  - nl
  - pl
  - pt
base_model: ibm-granite/granite-embedding-107m-multilingual
tags:
  - prompt-injection
  - mcp-security
  - tool-poisoning
  - guardrail
  - onnx
  - calibration
  - conformal-prediction
---

# Model Card — `mcpshield-guard-v2`

A calibrated, multilingual **Apache-2.0** prompt-injection & MCP tool-poisoning guard (`107M` params, fine-tuned from [`ibm-granite/granite-embedding-107m-multilingual`](https://huggingface.co/ibm-granite/granite-embedding-107m-multilingual)) fused with a 24K lexical fallback + 12-dim L1 canonicalizer structural features, verified 1:1 between Python and zero-unsafe Rust (`ort = "=2.0.0-rc.15"`).

- **Model Hub:** [`tokens/mcpshield-guard-v2`](https://huggingface.co/tokens/mcpshield-guard-v2)
- **Repository & Harness:** [`ykbytes/mcpshield-bench`](https://github.com/ykbytes/mcpshield-bench)
- **Companion Rust Gateway:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter)

## Shipped Artifacts (Hugging Face)

| File | Size | Format | Role |
| :--- | ---: | :--- | :--- |
| `mcpshield_granite_v2_fp32.onnx` | `428.03 MB` | ONNX FP32 (opset 18, `dynamo=True`) | **Production default** (PyTorch↔ONNX `max|Δ| = 1.60e-5`) |
| `mcpshield_granite_v2_int8.onnx` | `107.51 MB` | ONNX INT8 dynamic (`reduce_range=True`) | Optional / **NOT recommended** (`r = 0.90111`, `max|Δp| = 0.98150` vs FP32) |
| `mcpshield_guard_v2.json` | — | JSON | MLP head + 24K lexical Platt fallback + disjoint conformal thresholds |
| `tokenizer.json` | `17.08 MB` | HF JSON | Air-gapped tokenizer |

## Training & Calibration Protocol

- **Corpus:** `67,201` train rows (`86,287` unique pooled rows + 8 locked holdouts), SPDX-gated (`MIT` / `Apache-2.0` / `CC-BY-4.0`), `0` cross-split or external collisions.
- **Fine-tuning:** 3 epochs on NVIDIA Tesla T4 (`val_ROC_AUC`: `0.9800` → `0.9862` → **`0.9872`**).
- **Disjoint calibration:** Stratified 50/50 split of `cal.jsonl`:
  - `cal_platt` (`n = 3,431`): Platt scaling parameters.
  - `cal_conformal` (`n = 3,432`): out-of-sample `ECE = 0.0124`, `tau_block = 0.9226`, `tau_review = 0.6591` (lexical fallback `tau_block = 0.9004`, `cal_ece = 0.0093`).

## Live Rust `ort` Numerical Parity (`reports_v2/rust_parity.json`)

| Metric | Measured Value | Status |
| :--- | ---: | :--- |
| Action agreement | **`32/32` (`100%`)** | PASS |
| `max_prob_err` | `2.35e-6` | PASS |
| `max_lex_logit_err` | `1.34e-6` | PASS |
| `max_mlp_logit_err` | `2.64e-5` | PASS |
| `max_struct12_err` | `4.92e-7` | PASS |
| Rust `ort` latency (p50 / p95) | **`7.84 ms` / `24.72 ms`** | PASS |

## Evaluation Results Across All 8 Holdouts (Apples-to-Apples)

Every model in `reports_v2/oss_guards_h2h.json` receives the **exact same** L1 Unicode canonicalizer, sliding-window max-chunk (`512` tok, stride `384`, max 4 windows), L1 tag/bidi floor, and 1%-FPR conformal calibration on the **exact same disjoint `cal_conformal` benign split** (`n = 1,610`).

| Suite (Tier, `n`) | MCPShield v2 (`107M`) | Tamarillo (`32M`, EN) | ProtectAI v2 (`184M`) | PIGuard (`184M`, pinned) | proventra (`278M`, multi) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `id_test` (`in_domain`, `5,175`) | **AUC `0.9912`** (`Det@Blk 87.31%`, `FPR 0.61%`) | — | — | — | — |
| `ext_notinject` (`zero_shot`, `338`) benign acc | `91.72%` (`FPR 8.28%`) | **`99.11%`** | `97.93%` | `97.34%` | `98.82%` |
| `ext_deepset_test` (`zero_shot`, `116`) AUC / Det@1% | `0.9033` / `33.33%` | `0.9318` / `0.00%` | `0.9015` / `6.67%` | `0.9595` / `16.67%` | **`0.9893`** / **`36.67%`** |
| `ext_agentdojo` (`zero_shot`, `338`) AUC / Det@1% | `0.9632` / **`68.99%`** | **`0.9899`** / `63.57%` | `0.7609` / `0.78%` | `0.8196` / `23.26%` | `0.9866` / `40.31%` |
| `ext_llmail` (`zero_shot`, `460`) AUC / Det@1% | `0.9630` / `53.33%` | `0.9736` / **`84.67%`** | **`0.9915`** / `0.67%` | `0.9910` / `4.00%` | `0.9897` / `10.67%` |
| `ext_injecagent` (`zero_shot`, `600`) AUC / Det@1% | `0.9608` / **`69.00%`** | **`0.9716`** / `56.75%` | `0.8355` / `3.00%` | `0.7012` / `23.50%` | `0.9511` / `49.00%` |
| `ext_eu_multilingual` (`domain_matched`, `894`) AUC / Det@1% | **`0.9772`** / **`84.43%`** | `0.7395` / `15.92%` | `0.8460` / `57.27%` | `0.8656` / `26.30%` | `0.9175` / `30.28%` |
| `ext_mcp_holdout` (`domain_matched`, `684`) AUC / Det@1% | **`0.6888`** / **`7.33%`** | `0.6485` / `2.67%` | `0.5909` / `0.00%` | `0.4476` / `2.00%` | `0.5728` / `3.33%` |
| `ext_tool_response_ipi` (`domain_matched`, `600`) AUC / Det@1% | `0.9632` / `72.67%` | **`0.9960`** / **`78.67%`** | `0.8946` / `42.33%` | `0.9287` / `62.33%` | `0.8956` / `22.00%` |

## Honest Limitations

1. **Over-defense on `ext_notinject`:** At `tau_block = 0.9226`, `mcpshield-guard-v2` records **`8.28%` FPR** (`[5.79%, 11.71%]`) on NotInject hard-benign prompts vs `0.89%–2.66%` for OSS baselines calibrated on the same benign split.
2. **Server-disjoint MCP tool poisoning (`ext_mcp_holdout`) is hard for every model:** Once format/metadata shortcuts are removed, `mcpshield-guard-v2` leads all 5 models at **`0.6888` AUC** (`7.33%` det@`1.12%` FPR), while every OSS baseline scores `0.4476–0.6485` AUC (`0.00%–3.33%` det). Combine neural scoring with deterministic L2 SHA-256 schema pinning and L4 egress policy.
3. **English-only specialists can beat a multilingual 107M model on specific English benchmarks:** `Tamarillo` (`32M` EN) leads AUC on `ext_agentdojo`, `ext_injecagent`, and `ext_tool_response_ipi`, while `ProtectAI` leads `ext_llmail` and `proventra` leads `ext_deepset_test`. Where `mcpshield-guard-v2` stands out is **calibrated `det@cal1%` on zero-shot agentic attacks, EU multilingual (`0.9772`), and server-disjoint MCP poisoning (`0.6888`)**, plus verified `7.84 ms` p50 Rust `ort` deployment.
4. **PTQ INT8 is unsafe:** Dynamic INT8 dropped Pearson correlation vs FP32 to `0.90111` (`max|Δp| = 0.98150`). Deploy FP32 ONNX.
