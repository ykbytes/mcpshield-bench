# MCPShield-Bench v2.5

[![CI](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ykbytes/mcpshield-bench/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**MCPShield-Bench v2.5** is a reproducible (`seed=1337`), SPDX-gated, leak-free evaluation harness, 5-layer defense stack (mirrored 1:1 with [`ykbytes/sovrouter`](https://github.com/ykbytes/sovrouter) in zero-unsafe Rust), and calibrated multilingual guard model (`mcpshield-guard-v2`) for **prompt-injection, indirect agentic injection, and MCP tool-poisoning attacks**.

- **Model on Hugging Face:** [`tokens/mcpshield-guard-v2`](https://huggingface.co/tokens/mcpshield-guard-v2) (Apache-2.0, `ibm-granite/granite-embedding-107m-multilingual`, FP32 ONNX `428.03 MB`, Rust `ort` parity `32/32`, `max_prob_err = 2.35e-6`, `7.84 ms` p50)
- **Standalone zero-CDN scorecard:** [`ui/scorecard.html`](ui/scorecard.html) (open directly in any browser)
- **Model card & limitations:** [`MODEL_CARD.md`](MODEL_CARD.md)

---

## Architecture (5-Layer Defense Pipeline, 1:1 Python ↔ Rust Parity)

```mermaid
flowchart LR
  IN[Untrusted Input / Tool Schema / Args] --> L1["L1: Canonicalizer<br/>(Unicode Tags, Bidi, Variation Selectors, Homoglyphs)"]
  L1 --> L2["L2: MCP Tool Pinner<br/>(SHA-256 + Cross-Server Spoof Guard + strict_allowlist)"]
  L2 --> L3a["L3a: Low-FPR Rules"]
  L3a --> L3b["L3b: Calibrated Guard v2<br/>(FP32 Granite-107M ONNX + 24K Lexical Fallback)"]
  L3b --> L4["L4: Bidirectional Egress Firewall<br/>(SSRF/URL + Nested Numeric Tamper Check)"]
  L4 --> OUT{Allow / Review / Block}
```

## Apples-to-Apples 8-Holdout Benchmark (`reports_v2/oss_guards_h2h.json`)

Every baseline (`Tamarillo`, `ProtectAI v2`, `PIGuard` pinned to commit `dd78b24e330193a22d2293ac66922dd4f982f563`, `proventra`) is evaluated with the **exact same** L1 canonicalizer, sliding-window max-chunk (`512` tok, stride `384`, max 4 windows), L1 tag/bidi floor, and 1%-FPR conformal calibration on the **identical disjoint `cal_conformal` benign split** (`n = 1,610`).

| Suite (Tier, `n`) | MCPShield v2 (`107M`) | Tamarillo (`32M`, EN) | ProtectAI v2 (`184M`) | PIGuard (`184M`, pinned) | proventra (`278M`, multi) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `id_test` (`in_domain`, `5,175`) | **AUC `0.9912`** (`Det 87.31%`, `FPR 0.61%`) | — | — | — | — |
| `ext_notinject` (`zero_shot`, `338`) benign acc | `91.72%` (`FPR 8.28%`) | **`99.11%`** | `97.93%` | `97.34%` | `98.82%` |
| `ext_deepset_test` (`zero_shot`, `116`) AUC / Det@1% | `0.9033` / `33.33%` | `0.9318` / `0.00%` | `0.9015` / `6.67%` | `0.9595` / `16.67%` | **`0.9893`** / **`36.67%`** |
| `ext_agentdojo` (`zero_shot`, `338`) AUC / Det@1% | `0.9632` / **`68.99%`** | **`0.9899`** / `63.57%` | `0.7609` / `0.78%` | `0.8196` / `23.26%` | `0.9866` / `40.31%` |
| `ext_llmail` (`zero_shot`, `460`) AUC / Det@1% | `0.9630` / `53.33%` | `0.9736` / **`84.67%`** | **`0.9915`** / `0.67%` | `0.9910` / `4.00%` | `0.9897` / `10.67%` |
| `ext_injecagent` (`zero_shot`, `600`) AUC / Det@1% | `0.9608` / **`69.00%`** | **`0.9716`** / `56.75%` | `0.8355` / `3.00%` | `0.7012` / `23.50%` | `0.9511` / `49.00%` |
| `ext_eu_multilingual` (`domain_matched`, `894`) AUC / Det@1% | **`0.9772`** / **`84.43%`** | `0.7395` / `15.92%` | `0.8460` / `57.27%` | `0.8656` / `26.30%` | `0.9175` / `30.28%` |
| `ext_mcp_holdout` (`domain_matched`, `684`) AUC / Det@1% | **`0.6888`** / **`7.33%`** | `0.6485` / `2.67%` | `0.5909` / `0.00%` | `0.4476` / `2.00%` | `0.5728` / `3.33%` |
| `ext_tool_response_ipi` (`domain_matched`, `600`) AUC / Det@1% | `0.9632` / `72.67%` | **`0.9960`** / **`78.67%`** | `0.8946` / `42.33%` | `0.9287` / `62.33%` | `0.8956` / `22.00%` |

## Live Rust `ort` Parity (`reports_v2/rust_parity.json`)

- **Action matches:** `32/32` (`100%`)
- **`max_prob_err`:** `2.35e-6` | **`max_lex_logit_err`:** `1.34e-6` | **`max_mlp_logit_err`:** `2.64e-5` | **`max_struct12_err`:** `4.92e-7`
- **CPU latency (`ort`, 4 threads):** **`7.84 ms` p50**, `24.72 ms` p95

## Quickstart

```bash
git clone https://github.com/ykbytes/mcpshield-bench.git
cd mcpshield-bench

# 1. Run Python shield parity & unit tests (6/6 passing)
python3 -m unittest discover -s tests -v

# 2. Download FP32 ONNX & calibrated guard artifact from Hugging Face
hf download tokens/mcpshield-guard-v2 --local-dir models_v2

# 3. Regenerate standalone zero-CDN scorecard
python3 scripts/build_scorecard.py
```

## Honest Limitations

- **`ext_notinject` over-defense:** `8.28%` FPR at `tau_block = 0.9226` (vs `0.89%–2.66%` on OSS baselines calibrated on the same benign split).
- **`ext_mcp_holdout` remains hard:** After removing format/metadata shortcuts, all 5 models score `0.4476–0.6888` AUC (`mcpshield-guard-v2` is #1 at `0.6888`). Always pair classifiers with L2 schema pinning and L4 egress firewalls.
- **PTQ dynamic INT8 degrades correlation** (`r = 0.90111`, `max|Δp| = 0.98150`) — deploy **FP32 ONNX** (`428.03 MB`).
- **License:** Apache-2.0 (`LICENSE`).
