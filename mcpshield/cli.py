"""CLI for MCPShield-Bench: build corpus, evaluate 5-layer defense, and inspect reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_ingest import build_hf_corpus
from .dedupe_split import dedupe_and_split
from .defense import GuardClassifierAdapter, ShieldPipeline
from .generators import build_all_synthetic
from .harness import evaluate_suite


def main() -> None:
    ap = argparse.ArgumentParser(description="MCPShield-Bench CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build combined HF + synthetic dataset with zero-leakage splits")
    p_build.add_argument("--out-dir", default="data")
    p_build.add_argument("--max-per-hf", type=int, default=600)
    p_build.add_argument("--skip-hf", action="store_true")
    p_build.add_argument("--seed", type=int, default=1337)

    p_eval = sub.add_parser("evaluate", help="Run self-auditing harness on a JSONL split")
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--classifier-json", default=None)
    p_eval.add_argument("--onnx-model", default=None)
    p_eval.add_argument("--tokenizer", default=None)
    p_eval.add_argument("--out", default="reports_v2/eval_report.json")

    args = ap.parse_args()
    if args.cmd == "build":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        if not args.skip_hf:
            hf_rows, manifest = build_hf_corpus(max_per_source=args.max_per_hf, out_manifest=Path("manifests/datasets.jsonl"))
            rows.extend(hf_rows)
            print(f"Loaded {len(hf_rows)} permissive HF rows across {sum(1 for m in manifest if m.get('loaded', 0) > 0)} datasets")
        syn = build_all_synthetic(seed=args.seed)
        rows.extend(syn)
        print(f"Generated {len(syn)} synthetic gap rows + hard-benign twins (seed={args.seed})")
        deduped, stats = dedupe_and_split(rows, seed=args.seed)
        by_split = {}
        for r in deduped:
            by_split.setdefault(r["split"], []).append(r)
        for sp, srows in by_split.items():
            (out_dir / f"{sp}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in srows) + "\n", encoding="utf-8")
        Path("reports").mkdir(exist_ok=True)
        Path("reports/dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(stats, indent=2))
    elif args.cmd == "evaluate":
        cases = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
        clf = GuardClassifierAdapter()
        if args.classifier_json:
            clf.load_json_model(args.classifier_json)
        if args.onnx_model:
            clf.load_onnx(args.onnx_model, args.tokenizer)
        rep = evaluate_suite(cases, ShieldPipeline(classifier=clf))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in rep.items() if k != "surviving_bypasses_sample"}, indent=2))


if __name__ == "__main__":
    main()
