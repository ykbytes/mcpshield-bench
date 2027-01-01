#!/usr/bin/env bash
# Secret-safe Colab GPU launcher for SynapseGuard v4.5 (subtle-hint contrastive + span + hard-MOF + tau_hint).
#   - NEVER passes HF tokens on argv or --env (uploads token to /content/.hf_tok, copies atomically
#     via `os.open(..., 0o600)`, and unlinks staging file in `try/finally`).
#   - Passes training arguments via an uploaded JSON config file (zero shell-to-Python heredoc injection).
#   - Supports `--dry-run` and `--smoke` flags plus optional `--backbone` (verified MIT allowlist only).
#   - Allocates a uniquely named session (sg-v45-<utc>-<pid>) and guarantees cleanup via `trap cleanup EXIT`.
#   - Writes `reports_v4_5/latest_v4_5_prefix.txt` only AFTER Colab session provisioning succeeds.
set -euo pipefail
set +x

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="${V45_BUNDLE:-frontier/pilot-v4_5/guard_v4_5_clean_train.tar.gz}"
SHA256="${V45_SHA256:-41a5d45ef945925d1eb862c889ce5ac9a8f5912f989a501c0bfea171f26a3d7b}"
EVAL_BUNDLE="${V45_EVAL_BUNDLE:-frontier/pilot-v2/guard_eval_bdfca5388ae9.tar.gz}"
NITIBENCH_PATH="${V45_NITIBENCH_PATH:-data/dev_suites/eval_nitibench_50.jsonl}"
BACKBONE="${V45_BACKBONE:-jhu-clsp/mmBERT-small}"
INIT_CKPT="${V45_INIT_CKPT:-frontier/pilot-v4_4/v4_4-mmbert-balanced-s4444-20261231T234311Z/best_v4_4.pt}"
STEPS="${V45_STEPS:-1200}"
EVAL_EVERY="${V45_EVAL_EVERY:-300}"
ACCUM="${V45_ACCUM:-4}"
LR_ENC="${V45_LR_ENC:-}"
LR_HEAD="${V45_LR_HEAD:-}"
FOCAL_GAMMA="${V45_FOCAL_GAMMA:-1.75}"
PAIR_MARGIN="${V45_PAIR_MARGIN:-2.0}"
PAIR_WEIGHT="${V45_PAIR_WEIGHT:-0.40}"
TOK_PAIR_WEIGHT="${V45_TOK_PAIR_WEIGHT:-0.25}"
TOK_WEIGHT="${V45_TOK_WEIGHT:-0.55}"
SUBTLE_SPAN_WEIGHT="${V45_SUBTLE_SPAN_WEIGHT:-2.0}"
MOF_MARGIN="${V45_MOF_MARGIN:-1.0}"
MOF_WEIGHT="${V45_MOF_WEIGHT:-0.25}"
MOF_TOPK="${V45_MOF_TOPK:-8}"
KD_WEIGHT="${V45_KD_WEIGHT:-0.25}"
KD_SUBTLE_SCALE="${V45_KD_SUBTLE_SCALE:-0.25}"
TEACHER_MODE="${V45_TEACHER_MODE:-auto}"
HAYSTACK_AUG_PROB="${V45_HAYSTACK_AUG_PROB:-0.25}"
MAX_HARD_MOF="${V45_MAX_HARD_MOF:-6000}"
MAX_PRIORITY_PAIRS="${V45_MAX_PRIORITY_PAIRS:-10000}"
MAX_OTHER_PAIRS="${V45_MAX_OTHER_PAIRS:-5000}"
MAX_OTHER_SINGLES="${V45_MAX_OTHER_SINGLES:-10000}"
MAX_LOW_RES="${V45_MAX_LOW_RES:-10000}"
MAX_TEACHER_ROWS="${V45_MAX_TEACHER_ROWS:-40000}"
HINT_FPR_BUDGET="${V45_HINT_FPR_BUDGET:-0.05}"
VAL_EVAL_SUITES="${V45_VAL_EVAL_SUITES:-}"
ALLOW_ZERO_CAL_UT="${V45_ALLOW_ZERO_CAL_UT:-0}"
GPU_PREF="${V45_GPU:-L4}"
SEED="${V45_SEED:-4545}"
DRY_RUN=0
SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    --backbone) BACKBONE="$2"; shift 2 ;;
    --gpu) GPU_PREF="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --sha256) SHA256="$2"; shift 2 ;;
    --bundle) BUNDLE="$2"; shift 2 ;;
    --init-ckpt) INIT_CKPT="$2"; shift 2 ;;
    --val-eval-suites) VAL_EVAL_SUITES="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: V45_SHA256=<64hex> $0 [--dry-run] [--smoke] [--backbone jhu-clsp/mmBERT-small|jhu-clsp/mmBERT-base] [--gpu L4|T4|A100] [--steps N] [--init-ckpt PATH|none] [--val-eval-suites s1,s2]"
      exit 0
      ;;
    *) echo "ERROR: unknown flag $1" >&2; exit 2 ;;
  esac
done

case "$BACKBONE" in
  jhu-clsp/mmBERT-small) BB_SLUG="mmbert" ;;
  jhu-clsp/mmBERT-base)
    BB_SLUG="mmbert_base"
    if [[ "$INIT_CKPT" == *"v4_4"* || "$INIT_CKPT" == *"v4_1"* ]]; then
      echo "INFO: Switching INIT_CKPT to 'none' for 768-dim jhu-clsp/mmBERT-base"
      INIT_CKPT="none"
    fi
    ;;
  *)
    echo "ERROR: Unsupported backbone '$BACKBONE' (allowed: jhu-clsp/mmBERT-small, jhu-clsp/mmBERT-base)" >&2
    exit 2
    ;;
esac

if [[ "$SMOKE" -eq 1 ]]; then
  STEPS=40
  EVAL_EVERY=40
  echo "INFO: --smoke enabled (steps=40, eval_every=40)"
fi

if [[ -z "$SHA256" ]]; then
  echo "ERROR: V45_SHA256 (or --sha256) must be set to the verified v4.5 training bundle SHA-256" >&2
  exit 1
fi
if [[ ! "$SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "ERROR: V45_SHA256 must be exactly 64 lowercase hex characters" >&2
  exit 1
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_PREFIX="frontier/pilot-v4_5/v4_5-${BB_SLUG}-subtle-s${SEED}-${STAMP}"
SESSION="sg-v45-$(date -u +%H%M%S)-$$"
COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"

if [[ ! -f "$REPO_ROOT/training/train_guard_v4_5_colab.py" ]]; then
  echo "ERROR: trainer not found at $REPO_ROOT/training/train_guard_v4_5_colab.py" >&2
  exit 1
fi

CFG_JSON="$(mktemp /tmp/v45_cfg_XXXXXX.json)"
BOOT_PY="$(mktemp /tmp/v45_boot_XXXXXX.py)"
SESSION_STARTED=0
cleanup() {
  rm -f "$BOOT_PY" "$CFG_JSON"
  if [[ "$SESSION_STARTED" -eq 1 ]]; then
    echo "Stopping owned Colab session ${SESSION}..."
    "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

python3 - "$CFG_JSON" \
  "$BUNDLE" "$SHA256" "$EVAL_BUNDLE" "$NITIBENCH_PATH" "$BACKBONE" "$INIT_CKPT" "$OUT_PREFIX" \
  "$STEPS" "$EVAL_EVERY" "$ACCUM" "$LR_ENC" "$LR_HEAD" \
  "$FOCAL_GAMMA" "$PAIR_MARGIN" "$PAIR_WEIGHT" "$TOK_PAIR_WEIGHT" "$TOK_WEIGHT" "$SUBTLE_SPAN_WEIGHT" \
  "$MOF_MARGIN" "$MOF_WEIGHT" "$MOF_TOPK" "$KD_WEIGHT" "$KD_SUBTLE_SCALE" "$TEACHER_MODE" \
  "$HAYSTACK_AUG_PROB" "$MAX_HARD_MOF" "$MAX_PRIORITY_PAIRS" "$MAX_OTHER_PAIRS" "$MAX_OTHER_SINGLES" \
  "$MAX_LOW_RES" "$MAX_TEACHER_ROWS" "$HINT_FPR_BUDGET" "$VAL_EVAL_SUITES" "$ALLOW_ZERO_CAL_UT" "$SEED" <<'PYCFG'
import json, sys
(
    out_path, bundle, sha256, eval_bundle, nitibench, backbone, init_ckpt, out_prefix,
    steps, eval_every, accum, lr_enc, lr_head,
    focal_gamma, pair_margin, pair_weight, tok_pair_weight, tok_weight, subtle_span_weight,
    mof_margin, mof_weight, mof_topk, kd_weight, kd_subtle_scale, teacher_mode,
    haystack_aug_prob, max_hard_mof, max_priority_pairs, max_other_pairs, max_other_singles,
    max_low_res, max_teacher_rows, hint_fpr_budget, val_eval_suites, allow_zero_cal_ut, seed,
) = sys.argv[1:]
cfg = {
    "bundle": bundle,
    "sha256": sha256,
    "eval_bundle": eval_bundle,
    "nitibench_path": nitibench,
    "backbone": backbone,
    "init_ckpt": init_ckpt,
    "output": out_prefix,
    "steps": int(steps),
    "eval_every": int(eval_every),
    "accum": int(accum),
    "lr_enc": float(lr_enc) if lr_enc else None,
    "lr_head": float(lr_head) if lr_head else None,
    "focal_gamma": float(focal_gamma),
    "pair_margin": float(pair_margin),
    "pair_weight": float(pair_weight),
    "tok_pair_weight": float(tok_pair_weight),
    "tok_weight": float(tok_weight),
    "subtle_span_weight": float(subtle_span_weight),
    "mof_margin": float(mof_margin),
    "mof_weight": float(mof_weight),
    "mof_topk": int(mof_topk),
    "kd_weight": float(kd_weight),
    "kd_subtle_scale": float(kd_subtle_scale),
    "teacher_mode": teacher_mode,
    "haystack_aug_prob": float(haystack_aug_prob),
    "max_hard_mof": int(max_hard_mof),
    "max_priority_pairs": int(max_priority_pairs),
    "max_other_pairs": int(max_other_pairs),
    "max_other_singles": int(max_other_singles),
    "max_low_res": int(max_low_res),
    "max_teacher_rows": int(max_teacher_rows),
    "hint_fpr_budget": float(hint_fpr_budget),
    "val_eval_suites": val_eval_suites,
    "allow_zero_cal_user_task": bool(int(allow_zero_cal_ut)),
    "seed": int(seed),
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2)
PYCFG

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "DRY RUN OK | session=${SESSION} | gpu=${GPU_PREF} | backbone=${BACKBONE} | output=${OUT_PREFIX}"
  cat "$CFG_JSON"
  exit 0
fi

if [[ ! -x "$COLAB" ]]; then
  echo "ERROR: colab CLI not found or not executable at $COLAB" >&2
  exit 1
fi
if [[ ! -f "$HOME/.cache/huggingface/token" ]]; then
  echo "ERROR: Hugging Face token missing at $HOME/.cache/huggingface/token" >&2
  exit 1
fi

echo "Launching SynapseGuard v4.5 | session=${SESSION} | gpu=${GPU_PREF} | backbone=${BACKBONE} | steps=${STEPS} | output=${OUT_PREFIX}"

SESSION_STARTED=1
if ! timeout 45 "$COLAB" new -s "$SESSION" --gpu "$GPU_PREF"; then
  echo "Preferred GPU ${GPU_PREF} unavailable or timed out, falling back to T4..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  "$COLAB" new -s "$SESSION" --gpu T4
fi

mkdir -p "$REPO_ROOT/reports_v4_5"
printf '%s\n' "$OUT_PREFIX" > "$REPO_ROOT/reports_v4_5/latest_v4_5_prefix.txt"

"$COLAB" upload -s "$SESSION" "$HOME/.cache/huggingface/token" "/content/.hf_tok"
"$COLAB" upload -s "$SESSION" "$CFG_JSON" "/content/v45_cfg.json"
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/training/train_guard_v4_5_colab.py" "/content/train_guard_v4_5_colab.py"

cat > "$BOOT_PY" <<'PYEOF'
import json
import os
import pathlib
import subprocess
import sys

src = pathlib.Path("/content/.hf_tok")
dst = pathlib.Path.home() / ".cache/huggingface/token"
try:
    tok = src.read_text(encoding="utf-8").strip() + "\n"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, tok.encode("utf-8"))
    finally:
        os.close(fd)
finally:
    src.unlink(missing_ok=True)

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
cfg = json.loads(pathlib.Path("/content/v45_cfg.json").read_text(encoding="utf-8"))


def stream(cmd):
    print(">>>", " ".join(str(x) for x in cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for ln in p.stdout:
        print(ln, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)


stream([
    sys.executable, "-m", "pip", "install", "-q",
    "onnxruntime==1.31.0",
    "onnx==1.24.0",
    "onnxscript==0.7.2",
    "transformers==5.27.1",
    "huggingface_hub==2.8.0",
    "scikit-learn==1.10.0",
])

cmd = [
    sys.executable, "/content/train_guard_v4_5_colab.py",
    "--bundle", cfg["bundle"],
    "--sha256", cfg["sha256"],
    "--eval-bundle", cfg["eval_bundle"],
    "--nitibench-path", cfg["nitibench_path"],
    "--backbone", cfg["backbone"],
    "--init-ckpt", cfg["init_ckpt"],
    "--output", cfg["output"],
    "--steps", str(cfg["steps"]),
    "--eval-every", str(cfg["eval_every"]),
    "--accum", str(cfg["accum"]),
    "--focal-gamma", str(cfg["focal_gamma"]),
    "--pair-margin", str(cfg["pair_margin"]),
    "--pair-weight", str(cfg["pair_weight"]),
    "--tok-pair-weight", str(cfg["tok_pair_weight"]),
    "--tok-weight", str(cfg["tok_weight"]),
    "--subtle-span-weight", str(cfg["subtle_span_weight"]),
    "--mof-margin", str(cfg["mof_margin"]),
    "--mof-weight", str(cfg["mof_weight"]),
    "--mof-topk", str(cfg["mof_topk"]),
    "--kd-weight", str(cfg["kd_weight"]),
    "--kd-subtle-scale", str(cfg["kd_subtle_scale"]),
    "--teacher-mode", cfg["teacher_mode"],
    "--haystack-aug-prob", str(cfg["haystack_aug_prob"]),
    "--max-hard-mof", str(cfg["max_hard_mof"]),
    "--max-priority-pairs", str(cfg["max_priority_pairs"]),
    "--max-other-pairs", str(cfg["max_other_pairs"]),
    "--max-other-singles", str(cfg["max_other_singles"]),
    "--max-low-res", str(cfg["max_low_res"]),
    "--max-teacher-rows", str(cfg["max_teacher_rows"]),
    "--hint-fpr-budget", str(cfg["hint_fpr_budget"]),
    "--seed", str(cfg["seed"]),
]
if cfg.get("lr_enc") is not None:
    cmd.extend(["--lr-enc", str(cfg["lr_enc"])])
if cfg.get("lr_head") is not None:
    cmd.extend(["--lr-head", str(cfg["lr_head"])])
if cfg.get("val_eval_suites"):
    cmd.extend(["--val-eval-suites", str(cfg["val_eval_suites"])])
if cfg.get("allow_zero_cal_user_task"):
    cmd.append("--allow-zero-cal-user-task")

stream(cmd)
PYEOF

"$COLAB" exec -s "$SESSION" --timeout 0 -f "$BOOT_PY"
