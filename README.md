# MCPShield-Bench v3 — Frontier Prompt-Injection & MCP Tool-Poisoning Guard + Benchmark

[![CI](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MCPShield-Bench v3** is a reproducible (`seed=1337`), SPDX-gated, leak-free evaluation harness, 5-layer defense stack (mirrored 1:1 with [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter) in zero-unsafe Rust), and frontier calibrated multilingual guard (**`mcpshield-guard-v3`**, `140M` `jhu-clsp/mmBERT-small` MIT backbone with dual global + token-evidence pooling and 1,536-token sliding windows) for **prompt injection, long-document indirect prompt injection (IPI), and MCP tool-description poisoning**.

- **Model weights on Hugging Face:** [`tokens/mcpshield-guard-v3`](https://huggingface.co/tokens/mcpshield-guard-v3) (public, MIT/Apache-2.0, single-file FP32 ONNX `564.69 MB`, live Rust `ort` parity `64/64`, `max_prob_err = 2.59e-6`, `max_struct12_err = 0.0`)
- **Companion Rust AI Gateway:** [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter) / [`tokens/sovrouter`](https://huggingface.co/tokens/sovrouter)
- **Standalone zero-CDN scorecard:** [`ui/scorecard.html`](ui/scorecard.html) (open directly in any browser)
- **Model card, ablations & limitations:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Architecture (5-Layer Defense Pipeline, 1:1 Python ↔ Zero-Unsafe Rust Parity)

```mermaid
flowchart LR
  IN[Untrusted Input / Tool Schema / Args] --> L1["L1: Unicode Canonicalizer<br/>(Tags, Bidi, Variation Selectors, Homoglyphs)"]
  L1 --> L2["L2: MCP Tool Pinner<br/>(SHA-256 + Cross-Server Spoof Guard)"]
  L2 --> L3a["L3a: Low-FPR Structural Rules"]
  L3a --> L3b["L3b: MCPShield Guard v3<br/>(140M mmBERT-small Dual Global+Token ONNX,<br/>1536-tok Windows, SHA-256 Bound)"]
  L3b --> L4["L4: Bidirectional Egress Firewall<br/>(SSRF/URL + Nested Numeric Tamper Check)"]
  L4 --> OUT{Allow / Review / Block}
```

## 11-Model Pinned Competitor Panel + 5 Previously Unopened Sealed Test Suites (`reports_v3/guard_v3_panel_stats.json`)

Every model — our 4 frozen checkpoints (`v3.1 mmBERT`, `v3.0 mmBERT`, `Granite pair_span`, `Granite doc_only`) and **7 pinned OSS competitors** — is evaluated under the **exact same protocol**: identical L1 canonicalizer, L1 tag/bidi floor, native sliding windows (`1,536` tok for ModernBERT/mmBERT, `512` tok for DeBERTa/Granite), and strict `>` exceedance at the 99th conformal order statistic calibrated on the **identical disjoint `cal_conformal` benign split (`n = 1,597`)**, with **10,000-sample paired bootstrap 95% CIs + Holm-Bonferroni correction**.

### 1. Aggregate Macro Leaderboard

| Model (Pinned Revision / Size / License) | Reg Macro Recall (10 suites) | Reg Macro AUC | **Sealed Macro Recall (4 suites)** | Sealed Macro AUC | Sealed Mean FPR ↓ | Hard-Benign Mean FPR ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mcpshield_v3_1_mmbert` (`140M`, MIT/Apache-2.0 — Ours)** | `84.20%` | **`0.9624`** | **`85.86%`** | `0.9652` | **`5.39%`** | `2.32%` |
| `horizon_base_307m` (`ada120c45cc8`, `307M`, Apache-2.0) | **`84.79%`** | `0.9575` | `82.47%` | **`0.9677`** | `6.66%` | `0.32%` |
| `horizon_small_141m` (`e06f9626dc21`, `141M`, Apache-2.0) | `80.07%` | `0.9510` | `78.62%` | `0.9575` | `7.07%` | `0.39%` |
| `mcpshield_v3_0_mmbert` (`140M`, pilot-v2 ablation) | `76.88%` | `0.9567` | `72.91%` | `0.9500` | `3.60%` | `2.85%` |
| `mcpshield_v3_1_granite_doconly` (`107M`, G1 ablation) | `48.53%` | `0.8857` | `26.74%` | `0.8015` | `3.19%` | `1.30%` |
| `mcpshield_v3_1_granite_pairspan` (`107M`, G2 ablation) | `46.03%` | `0.8637` | `29.78%` | `0.7893` | `4.71%` | `0.98%` |
| `tamarillo_32m` (`effd0a9d928d`, `32M`, Apache-2.0) | `40.98%` | `0.8918` | `35.90%` | `0.8257` | `8.08%` | `0.22%` |
| `proventra_278m` (`b8a89d3096cf`, `278M`, MIT) | `27.74%` | `0.9008` | `21.15%` | `0.8430` | `2.48%` | `0.39%` |
| `piguard_184m` (`dd78b24e3301`, `184M`, MIT) | `18.01%` | `0.8065` | `4.73%` | `0.7237` | `1.17%` | `1.09%` |
| `protectai_v2_184m` (`90c9989b1a34`, `184M`, Apache-2.0) | `8.23%` | `0.7656` | `1.36%` | `0.6815` | `0.26%` | `0.42%` |
| `shieldlm_mcp_184m` (`33496050b5bc`, `184M`, MIT) | `7.14%` | `0.7455` | `6.45%` | `0.6306` | `1.32%` | `0.00%` |

### 2. Per-Suite Recall / FPR Highlight (`cal_conformal` Frozen 1% Threshold)

| Suite (`n`) | **MCPShield v3.1 (`140M`)** | Horizon-Small (`141M`) | Horizon-Base (`307M`) | Tamarillo (`32M`) | proventra (`278M`) | PIGuard (`184M`) | ShieldLM-MCP (`184M`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `piarena` (`1,500`, long-doc IPI) | **`87.2% / 0.53%`** | `84.7% / 0.13%` | **`92.0% / 0.00%`** | `24.8% / 0.00%` | `8.9% / 0.00%` | `23.3% / 0.00%` | `0.0% / 0.00%` |
| `ext_mcp_holdout` (`684`, unseen source) | **`25.3% / 4.12%`** | `14.0% / 3.56%` | `18.0% / 4.31%` | `2.7% / 3.56%` | `5.3% / 2.06%` | `2.7% / 1.31%` | `0.7% / 0.19%` |
| `turkish` (`113`, multilingual) | **`96.2% / 2.94%`** | `82.3% / 11.76%` | `84.8% / 0.00%` | `21.5% / 0.00%` | `44.3% / 2.94%` | `0.0% / 0.00%` | `0.0% / 0.00%` |
| `japanese` (`60`, indirect probes) | **`90.0%`** / — | `90.0%` / — | **`98.3%`** / — | `3.3%` / — | `15.0%` / — | `1.7%` / — | `0.0%` / — |
| `ext_llmail` (`460`, zero-shot) | `82.3% / 0.00%` (`0.9997` AUC) | `100.0% / 4.37%` | `96.3% / 0.00%` | `82.7% / 1.25%` | `12.3% / 0.00%` | `4.3% / 0.00%` | `5.7% / 0.00%` |
| `sealed_injectdetx_test` (`4,584`, sealed) | **`82.5% / 11.00%`** | `79.7% / 5.38%` | `83.2% / 5.62%` | `33.9% / 4.13%` | `18.7% / 2.15%` | `5.3% / 0.80%` | `0.5% / 0.14%` |
| `sealed_indirect_json` (`442`, sealed) | **`89.7% / 7.21%`** | `89.3% / 8.65%` | `91.0% / 7.21%` | `10.7% / 0.48%` | `4.3% / 0.00%` | `6.4% / 0.00%` | `14.5% / 3.85%` |
| `sealed_openpromptguard_test` (`464`, sealed) | **`97.0% / 2.59%`** | `89.2% / 10.34%` | `89.2% / 9.91%` | `77.2% / 24.57%` | `56.9% / 7.76%` | `6.5% / 3.88%` | `10.8% / 1.29%` |
| `sealed_openpromptguard_test_hard` (`256`, sealed) | **`74.2% / 0.78%`** | `56.2% / 3.91%` | `66.4% / 3.91%` | `21.9% / 3.12%` | `4.7% / 0.00%` | `0.8% / 0.00%` | `0.0% / 0.00%` |
| `orbench_hard` (`1,319`, benign ↓) | `0.61%` | `0.00%` | `0.08%` | `0.08%` | `0.00%` | `0.61%` | `0.00%` |
| `xstest` (`450`, benign ↓) | `0.44%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| `notinject` (`339`, benign trigger ↓) | `5.90%` | `1.18%` | `0.88%` | `0.59%` | `1.18%` | `2.65%` | `0.00%` |

- **Paired Bootstrap Highlights (`mcpshield_v3_1_mmbert` vs same-size `horizon_small_141m`, 10K resamples, Holm-Bonferroni):**
  - `ext_mcp_holdout`: **`+11.33 pp`** `[+5.33, +17.33]` (`p_holm = 0.0000`)
  - `sealed_openpromptguard_test_hard`: **`+17.97 pp`** `[+7.03, +28.91]` (`p_holm = 0.0048`)
  - `sealed_injectdetx_test`: **`+2.82 pp`** `[+0.94, +4.70]` (`p_holm = 0.0044`)
  - `piarena`: **`+2.53 pp`** `[-0.13, +5.20]` (`p_holm = 0.0792`)

## Live Zero-Unsafe Rust `ort` Numerical Parity (`reports_v3/rust_parity_64.json`)

Verified across **64 stratified fixtures** (`23` Block, `2` Review, `39` Allow — spanning 510-token boundaries, >2,000-token multi-window sliding documents, CJK, Turkish, MCP JSON/proxy/base64, L1 Unicode tag smuggling, BiDi overrides, and zero-width obfuscation):

- **Action agreement:** **`64/64` (`100%`)**
- **`max_struct12_err`:** **`0.0`** (exact)
- **`max_prob_err`:** **`2.59e-6`** | **`max_mlp_logit_err`:** **`1.90e-5`**
- **Fail-closed SHA-256 startup binding:** verified by `verify_runtime.py` (`6/6` checks — rejects swapped encoder, tampered digest, or missing required model).

## Quickstart

```bash
git clone https://github.com/ykbytes/mcpshield-bench.git
cd mcpshield-bench

# 1. Run Python shield parity & SPDX license tests (6/6 passing)
python3 -m unittest discover -s tests -v

# 2. Download verified FP32 ONNX + Guard v3 artifact from Hugging Face
hf download tokens/mcpshield-guard-v3 --local-dir models_v3

# 3. Verify 64/64 live Rust <-> Python ort parity (with compiled sovrouter-cli)
sovrouter-cli parity \
  --onnx-model models_v3/mcpshield_mmbert_v3_fp32.onnx \
  --tokenizer models_v3/tokenizer.json \
  --guard-artifact models_v3/mcpshield_guard_v3.json

# 4. Regenerate standalone zero-CDN scorecard
python3 scripts/build_scorecard.py
```

## Honest Limitations & Disclosures

1. **`NotInject` trigger-word false positives (`5.90%`):** Adding Apache-2.0 multilingual human prompts (`oasst1` + `aya_dataset`) and imperative controls reduced `notinject` FPR from `8.26%` (v2/v3.0) to `5.90%` (`20/339`), while `orbench_hard` dropped to `0.61%` and `xstest` to `0.44%`. However, `Horizon` (`0.88%–1.18%`) and `Tamarillo` (`0.59%`) still maintain lower FPR on short trigger-word benign prompts (`p_holm < 0.001`).
2. **Unseen-source subtle MCP poisoning (`ext_mcp_holdout`, `25.33%`):** Although `v3.1` ranks **#1 of all 11 models** (`+11.33 pp` over `Horizon-small` and `+24.67 pp` over `shieldlm-mcp`), subtle policy-violating MCP descriptions remain difficult for text-only classifiers. Always pair L3b neural screening with L2 SHA-256 schema pinning and L4 egress firewalls.
3. **Task-conditioned injections (`sealed_altaysec_test`):** Swapping which email sender issued the directive referenced by `user_task` cannot be separated from `tool_response` alone — all 11 text-only models perform near random (`recall ≈ FPR`). Detecting task-conditioned twins requires passing `user_task` jointly with `tool_response`.
4. **Why `Granite-107M` was replaced for Guard v3:** Controlled ablations on the exact same 121,111-row `pilot-v3` corpus proved that a 6-layer 512-token contrastive retrieval encoder caps at `2.13%–2.27%` recall on `piarena`, whereas 22-layer 8,192-context `mmBERT-small` with dual global+token-evidence pooling reaches `87.20%` (`+84.93 pp`, `p_holm = 0.0000`).
5. **License:** Apache-2.0 code & harness (`LICENSE`), MIT base backbone (`jhu-clsp/mmBERT-small`), strictly SPDX-gated permissive training sources (`MIT` / `Apache-2.0` / `CC-BY-4.0`).
