# Contributing to SynapseGuard

Every change must pass these verification gates before landing on `main`:

1. **Unit & SDK tests:**
   ```bash
   make test      # python3 -m unittest discover -s tests -v
   ```
2. **Fail-closed SPDX license manifest (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0` only):**
   ```bash
   make licenses
   ```
3. **Zero evaluation leakage & honest trade-offs:**
   Never train, calibrate, or select checkpoints on sealed third-party evaluation suites (`piarena`, `ext_llmail`, `ext_injecagent`, `ext_tool_response_ipi`, `ext_agentdojo`, `ext_mcp_holdout`, `deepset_test`, `notinject`, `orbench_hard`, `xstest`, `eval_nitibench_50`, `guard_100_prompts`). Disclose both regressions and same-generator caveats.
4. **Live Rust `ort` parity & secret hygiene:**
   - Any model export must pass `64/64` live parity in `ykbytes/synapsegate`.
   - Run `make secret-scan` and never commit tokens, raw datasets, ONNX weights, or local home paths.
