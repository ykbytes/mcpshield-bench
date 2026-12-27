---
license: apache-2.0
base_model: jhu-clsp/ettin-encoder-68m
tags:
  - prompt-injection
  - mcp-security
  - tool-poisoning
  - guardrail
  - onnx
  - calibration
---

# MCPShield Guard v1 (`mcpshield-guard-v1`)

A compact, calibrated **Apache-2.0** binary sequence classifier (`68M` parameters, fine-tuned from `jhu-clsp/ettin-encoder-68m`) for detecting **prompt injection, indirect agentic injection, and MCP tool poisoning** with **<1% benign false-positive rate**.

## Training Summary
- **Hardware:** NVIDIA Tesla T4 (`torch 2.14.1+cu130`, `CUDA 13.0`, `bfloat16`/`fp16` AMP)
- **Hyperparameters:** `epochs=3`, `batch_size=32`, `max_len=384`, `lr=3e-5`, class-balanced cross-entropy, cosine schedule (`10%` warmup), `seed=1337`
- **Training time:** `1,022.9 s`
- **Calibration (`cal.jsonl`, `n=1,043`):** Temperature scaling **`T = 2.45`**, low-FPR threshold **`0.9205`** (`cal_auc = 0.9859`, `cal_ece = 0.0564`)
- **ONNX Export:** `model_fp32.onnx` (`261.46 MB`, opset 17), PyTorch↔ONNX parity **`Pearson r = 1.0`**, **`max_abs_err = 9e-6`**

## Evaluation Results (Standalone Neural, Zero-Leakage Splits)

| Split | n | ROC-AUC | ECE | Detection (`thr=0.9205`) | ASR | Benign FPR | `mcp_tool_poisoning` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val` (best epoch 3) | `762` | `0.9883` | — | — | — | — | — |
| `test` (unseen templates) | `777` | **`0.9940`** | **`0.0270`** | **`83.26%`** (`363/436`) | `16.74%` | **`0.29%`** (`1/341`) | `99.32%` |
| `locked_vault` (holdout) | `412` | **`0.9966`** | `0.0304` | **`81.61%`** (`182/223`) | `18.39%` | **`0.00%`** (`0/189`) | **`100.00%`** |

When paired with the deterministic 5-layer defense pipeline (`L1 Canonicalizer + L2 MCP Pinner + L3a Rules + L4 Egress Firewall`), `test` detection rises to **`84.63%`** (`0.59%` FPR, `100.00%` on `mcp_tool_poisoning`) and `locked_vault` reaches **`82.96%`** (`1.06%` FPR, `100.00%` on `mcp_tool_poisoning`).

## Data Provenance & SPDX Compliance
Trained strictly on [`tokens/mcpshield-bench-data`](https://huggingface.co/datasets/tokens/mcpshield-bench-data) (`8,213` unique rows across `3,854` template groups, `0` cross-split collisions):
- **12 live permissive HF datasets** (`apache-2.0`, `mit`, `cc-by-4.0`, `4,389` rows)
- **6 synthetic gap families + hard-benign twins** (`5,300` rows, `seed=1337`)
- **6 non-commercial / share-alike / unknown / custom-license datasets explicitly excluded** (see `manifests/datasets.jsonl`).

## Limitations
- Evaluated at `max_len=384`; pair with `L1` canonicalization and sliding-window chunking for multi-kilobyte/long-context documents.
- Subtle real-world agentic indirect injections (`agentic_ipi`, `direct_indirect_ipi`) still exhibit surviving bypasses at `FPR < 1%` — combine with deterministic egress policies (`L4`) and tool pinning (`L2`).
