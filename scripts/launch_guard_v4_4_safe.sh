#!/usr/bin/env bash
# Secret-safe Colab GPU launcher for SynapseGuard v4.4 (`140M` mmBERT-small + balanced [USER_TASK] + clean hard MOF).
#   - NEVER passes HF tokens on argv or --env (uploads token to /content/.hf_tok, copies atomically
#     via `os.open(..., 0o600)`, and unlinks staging file in `try/finally`).
#   - Passes training arguments via an uploaded JSON config file (zero shell-to-Python heredoc injection!).
#   - Allocates a uniquely named session (sg-v44-<utc>-<pid>) and guarantees cleanup via `trap cleanup EXIT`.
#   - Writes `latest_v4_4_prefix.txt` only AFTER Colab session provisioning succeeds.
set -euo pipefail
set +x

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="${V44_BUNDLE:-frontier/pilot-v4_4/guard_v4_4_clean_train.tar.gz}"
SHA256="${V44_SHA256:?V44_SHA256 must be set to the verified v4.4 training bundle SHA-256}"
EVAL_BUNDLE="${V44_EVAL_BUNDLE:-frontier/pilot-v2/guard_eval_bdfca5388ae9.tar.gz}"
NITIBENCH_PATH="${V44_NITIBENCH_PATH:-data/dev_suites/eval_nitibench_50.jsonl}"
INIT_CKPT="${V44_INIT_CKPT:-frontier/pilot-v4_1/v4_1-mmbert-focal-s4141-20261231T210310Z/best_v4_1.pt}"
STEPS="${V44_STEPS:-1600}"
EVAL_EVERY="${V44_EVAL_EVERY:-400}"
LR_ENC="${V44_LR_ENC:-8e-6}"
LR_HEAD="${V44_LR_HEAD:-1e-4}"
GPU_PREF="${V44_GPU:-L4}"
SEED="${V44_SEED:-4444}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_PREFIX="frontier/pilot-v4_4/v4_4-mmbert-balanced-s${SEED}-${STAMP}"
SESSION="sg-v44-$(date -u +%H%M%S)-$$"
COLAB="${COLAB_BIN:-$HOME/.local/bin/colab}"

if [[ ! -x "$COLAB" ]]; then
  echo "ERROR: colab CLI not found or not executable at $COLAB" >&2
  exit 1
fi
if [[ ! -f "$HOME/.cache/huggingface/token" ]]; then
  echo "ERROR: Hugging Face token missing at $HOME/.cache/huggingface/token" >&2
  exit 1
fi

BOOT_PY="$(mktemp /tmp/v44_boot_XXXXXX.py)"
CFG_JSON="$(mktemp /tmp/v44_cfg_XXXXXX.json)"
cleanup() {
  rm -f "$BOOT_PY" "$CFG_JSON"
  echo "Stopping owned Colab session ${SESSION}..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Launching SynapseGuard v4.4 | session=${SESSION} | gpu=${GPU_PREF} | steps=${STEPS} | output=${OUT_PREFIX}"

if ! timeout 40 "$COLAB" new -s "$SESSION" --gpu "$GPU_PREF"; then
  echo "Preferred GPU ${GPU_PREF} unavailable or timed out, falling back to T4..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  "$COLAB" new -s "$SESSION" --gpu T4
fi

# Record output prefix only AFTER provisioning succeeds.
mkdir -p "$REPO_ROOT/reports/v4_4"
printf '%s\n' "$OUT_PREFIX" > "$REPO_ROOT/reports/v4_4/latest_v4_4_prefix.txt"

python3 - "$CFG_JSON" "$BUNDLE" "$SHA256" "$EVAL_BUNDLE" "$NITIBENCH_PATH" "$INIT_CKPT" "$OUT_PREFIX" "$STEPS" "$EVAL_EVERY" "$LR_ENC" "$LR_HEAD" "$SEED" <<'PYCFG'
import json, sys
out_path, bundle, sha256, eval_bundle, nitibench, init_ckpt, out_prefix, steps, eval_every, lr_enc, lr_head, seed = sys.argv[1:]
cfg = {
    "bundle": bundle,
    "sha256": sha256,
    "eval_bundle": eval_bundle,
    "nitibench_path": nitibench,
    "init_ckpt": init_ckpt,
    "output": out_prefix,
    "steps": int(steps),
    "eval_every": int(eval_every),
    "lr_enc": float(lr_enc),
    "lr_head": float(lr_head),
    "seed": int(seed),
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2)
PYCFG

"$COLAB" upload -s "$SESSION" "$HOME/.cache/huggingface/token" "/content/.hf_tok"
"$COLAB" upload -s "$SESSION" "$CFG_JSON" "/content/v44_cfg.json"
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/training/train_guard_v4_4_colab.py" "/content/train_guard_v4_4_colab.py"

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

cfg_path = pathlib.Path("/content/v44_cfg.json")
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))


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
stream([
    sys.executable, "/content/train_guard_v4_4_colab.py",
    "--bundle", cfg["bundle"],
    "--sha256", cfg["sha256"],
    "--eval-bundle", cfg["eval_bundle"],
    "--nitibench-path", cfg["nitibench_path"],
    "--init-ckpt", cfg["init_ckpt"],
    "--output", cfg["output"],
    "--steps", str(cfg["steps"]),
    "--eval-every", str(cfg["eval_every"]),
    "--lr-enc", str(cfg["lr_enc"]),
    "--lr-head", str(cfg["lr_head"]),
    "--seed", str(cfg["seed"]),
])
PYEOF

"$COLAB" exec -s "$SESSION" --timeout 0 -f "$BOOT_PY"
