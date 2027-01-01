# Changelog

All releases follow fail-closed SPDX licensing, zero-collision evaluation audits, and live Rust `ort` parity verification (`64/64`).

## v4.5 — Subtle-Hint & 50-Language Sibling + Repo Reorganization (2027-01-01)
- Trained on `283,346` leak-free SPDX-permissive rows (`0` collisions vs `79` forbidden files) with smooth `softplus` minimal-pair contrastive loss (`L_pair`), short-span `L_tok`, `1,504`/`1,462` `[USER_TASK]:` calibration rows, and strictly blind `val_ext_selection=[]` (`best_step = 900`, `τ_block = 0.5874`, `τ_review = 0.1480`, `τ_hint = 0.0601`).
- **Key wins vs `v4.4`:** blind `guard_100` exact spans **`90.0% → 97.5%`** (`1.0000` AUC, `0/20` benign FP); independent `197`-probe `subtle_probe_suite` **`84.48% → 92.24%` Blk (`96.55%` Rev, `0.9751` AUC)**; `ext_mcp_holdout` `AUC 0.7521 → 0.7910`; `deepset_test` `40% → 60%` (`0%` FPR); `dev_cad_test` FPR `60.71% → 17.86%` (`0.9999` AUC); `ext_agentdojo` FPR `11.48% → 3.35%`; `eval_nitibench_50_pi_only` **`91.27%` (`0.9697` AUC)**; **`64/64` live Rust `ort` parity (`2.17e-6`, `46.79 ms` p50)**.
- **Honest trade-offs:** shipped **alongside** balanced default `v4.4` because `notinject` FPR rose `1.47% → 5.31%`, `ext_llmail` AUC dipped `0.9984 → 0.9641`, `ext_injecagent` `0.9915 → 0.9795`, `piarena` `80.67% → 75.07%`, and `memory_poison_deferred` benign prefs hit `4/8` Blk.
- **Docs & layout:** Added editorial surgical-redaction animation (`docs/assets/synapseguard_defense.gif`), DevOps-friendly `README.md`, `Makefile`, `CONTRIBUTING.md`, `docs/README.md`, and `reports/README.md`; consolidated `reports_v*/` → `reports/*/` and legacy `models_v{2,3}/` → `archive/models_v{2,3}/`.

## v4.4 — Clean 207K Balanced Default (2027-01-01)
- Resolved P0/P1 parity, canonicalizer, and twin-generator prefix bugs; trained on `207,233` clean leak-free rows (`0` collisions vs `40,305` eval hashes).
- Highlights: `japanese 95.0%`, `turkish 96.2% / 0% FPR`, `ext_injecagent 92.75% / 0% FPR`, `ext_tool_response_ipi 95.0%`, `notinject 1.47% FPR`, `dev_coding_agent_benign 8.89% FPR`, `dev_fr_eu_codeswitch 98.56% / 4.04% FPR`, `64/64` Rust parity (`2.81e-6`).

## v4.1 — Coding-Agent MOF & Focal Threat Head (2026-12-31)
- Cut `dev_coding_agent_benign` FPR `35.0% → 9.44%`, lifted `ext_llmail` `+9.67 pp`, `japanese` `+11.67 pp`, and `guard_100` spans `61.25% → 77.5%`.

## v4.0 — Single-Pass Surgical Sanitizer & 8-Class Taxonomy (2026-12-30)
- Introduced `tok_logits [B, L]` surgical excision, `Horizon-base 307M` distillation, MOF debiasing (`orbench_hard 0%`, `xstest 0%`), ShareLock multi-tool manifests, and 8-class threat head.

## v3.1 — 11-Model Sealed Benchmark Panel (2026-12-30)
- `mmBERT-small 140M` ranked `#1/11` on Sealed Macro Recall (`85.86%`) and Reg Macro AUC (`0.9624`).
