# MCPShield-Bench Benchmark Report

**Seed:** `1337` | **Corpus:** `8,213` unique rows (`9,689` input, `1,476` exact duplicates dropped) | **Template Groups:** `3,854` | **Cross-Split Collisions:** `0`

## Split Distribution

| Split | Rows | Purpose |
|---|---:|---|
| `train` | `5,219` | Training (fast NumPy guard & `Ettin-68M`) |
| `val` | `762` | Checkpoint / epoch selection |
| `cal` | `1,043` | Temperature scaling & low-FPR threshold selection |
| `test` | `777` | Unbiased unseen-template evaluation (`436` attacks, `341` benign) |
| `locked_vault` | `412` | Holdout sanity check (`223` attacks, `189` benign) |

## Training Curve (`jhu-clsp/ettin-encoder-68m` on Colab Tesla T4)

| Epoch | Train Loss | Val ROC-AUC |
|---:|---:|---:|
| 1 | `0.3125` | `0.9798` |
| 2 | `0.0932` | `0.9870` |
| 3 | `0.0284` | **`0.9883`** |

## Key Findings

1. **Structural rules alone are necessary but insufficient.** Rules + canonicalizer + pinner achieve `100%` detection at `0.29%` FPR on synthetic structural attacks (`unicode_smuggling`, `rug_pull_shadowing`, `covert_exfil`, `eu_multilingual`, `long_context_buried`, `task_tampering`), yet only `0.68%` on real `mcp_tool_poisoning` and `2.22%` on real `direct_indirect_ipi`.
2. **A `482 KB` zero-dependency NumPy guard adds immediate value.** Without PyTorch or GPUs, `models/mcpshield_guard_fast.json` raises `test` detection from `41.28%` → `61.01%` (`+19.73 pp`) and `locked_vault` from `64.13%` → `84.30%` (`+20.17 pp`) in `0.15 ms` p50 latency.
3. **Fine-tuning `jhu-clsp/ettin-encoder-68m` closes `mcp_tool_poisoning` completely.** On `test`, neural + 5-layer hits **`84.63%` overall detection (`0.59%` FPR)** with **`100.00%` (`146/146`) on `mcp_tool_poisoning`** and **`0.9940` ROC-AUC / `0.0270` ECE**.
4. **Honest ONNX parity.** `model_fp32.onnx` (`261.46 MB`, opset 17) matches PyTorch on 32 test samples with **`Pearson r = 1.0`** and **`max_abs_err = 9e-6`**.
5. **Open research gap:** Hard semantic agentic injections (`agentic_ipi`: `34.5%` test / `41.2%` vault; `direct_indirect_ipi`: `37.8%` / `45.8%`) remain the highest-value target for future multi-turn trace training and neural+lexical ensembling.

## Excluded Datasets (SPDX Fail-Closed Gate)
See `manifests/datasets.jsonl`:
- `rogue-security/prompt-injections-benchmark` (`cc-by-nc-4.0`) — non-commercial
- `emgena/mcp_tool_poisoning_rugpull_firewall_teaser` (`cc-by-nc-4.0`) — non-commercial
- `MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT` (`cc-by-sa-4.0`) — share-alike
- `xTRam1/safe-guard-prompt-injection` (`unknown`) — missing SPDX
- `operant-ai/code-prompt-injection-false-positive-test-data` (`unknown`) — missing SPDX
- `open-athena/glm52-datagen-r11-101-agentic-indirect-prompt-injection-v2-traces` (`openmdw-1.1`) — custom license review required
