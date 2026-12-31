#!/usr/bin/env bash
# Secret-safe Colab GPU launcher for SynapseGuard v4.1 (`140M` mmBERT-small + Focal + MOF + Spans).
#   - NEVER passes HF tokens on argv or --env (pushes ~/.cache/huggingface/token via `colab upload`
#     to /content/.hf_tok, chmod 600, deletes staging file before running training).
#   - Allocates a uniquely named session (sg-v41-$RANDOM) so other active sessions are untouched.
#   - Guarantees VM cleanup via `trap 'colab stop -s "$SESSION"' EXIT`.
set -euo pipefail
set +x

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="${V41_BUNDLE:-frontier/pilot-v4_1/guard_v4_1_train.tar.gz}"
SHA256="${V41_SHA256:-c096182cfa9d324c61d390210e556401079b26b7c6794f425e628402265cd4cf}"
EVAL_BUNDLE="${V41_EVAL_BUNDLE:-frontier/pilot-v2/guard_eval_bdfca5388ae9.tar.gz}"
INIT_CKPT="${V41_INIT_CKPT:-frontier/pilot-v4/v4-mmbert-distill-mof-20261230T214522Z/best_v4.pt}"
STEPS="${V41_STEPS:-1600}"
EVAL_EVERY="${V41_EVAL_EVERY:-400}"
GPU_PREF="${V41_GPU:-L4}"
SEED="${V41_SEED:-4141}"
OUT_PREFIX="frontier/pilot-v4_1/v4_1-mmbert-focal-s${SEED}-$(date -u +%Y%m%dT%H%M%SZ)"
SESSION="sg-v41-${RANDOM}"
COLAB="$HOME/.local/bin/colab"

mkdir -p "$REPO_ROOT/reports_v4_1"
printf '%s\n' "$OUT_PREFIX" > "$REPO_ROOT/reports_v4_1/latest_v4_1_prefix.txt"
echo "Launching SynapseGuard v4.1 | session=${SESSION} | gpu=${GPU_PREF} | steps=${STEPS} | output=${OUT_PREFIX}"

BOOT_PY=$(mktemp /tmp/v41_boot_XXXXXX.py)
cleanup() {
  rm -f "$BOOT_PY"
  echo "Stopping owned Colab session ${SESSION}..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
}
trap cleanup EXIT

if ! timeout 40 "$COLAB" new -s "$SESSION" --gpu "$GPU_PREF"; then
  echo "Preferred GPU ${GPU_PREF} unavailable or timed out, falling back to T4..."
  "$COLAB" stop -s "$SESSION" >/dev/null 2>&1 || true
  "$COLAB" new -s "$SESSION" --gpu T4
fi

"$COLAB" upload -s "$SESSION" "$HOME/.cache/huggingface/token" "/content/.hf_tok"
"$COLAB" upload -s "$SESSION" "$REPO_ROOT/training/train_guard_v4_1_colab.py" "/content/train_guard_v4_1_colab.py"

cat > "$BOOT_PY" <<PYEOF
import os, pathlib, subprocess, sys
src = pathlib.Path('/content/.hf_tok')
dst = pathlib.Path.home() / '.cache/huggingface/token'
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(src.read_text().strip() + '\n')
os.chmod(dst, 0o600)
src.unlink(missing_ok=True)

def stream(cmd):
    print('>>>', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for ln in p.stdout:
        print(ln, end='', flush=True)
    rc = p.wait()
    if rc != 0:
        raise SystemExit(rc)

stream([sys.executable, '-m', 'pip', 'install', '-q', 'onnxscript', 'onnxruntime==1.31.0', 'onnx', 'transformers', 'huggingface_hub', 'scikit-learn'])
stream([
    sys.executable, '/content/train_guard_v4_1_colab.py',
    '--bundle', '${BUNDLE}',
    '--sha256', '${SHA256}',
    '--eval-bundle', '${EVAL_BUNDLE}',
    '--init-ckpt', '${INIT_CKPT}',
    '--output', '${OUT_PREFIX}',
    '--steps', '${STEPS}',
    '--eval-every', '${EVAL_EVERY}',
    '--seed', '${SEED}',
])
PYEOF

"$COLAB" exec -s "$SESSION" --timeout 0 -f "$BOOT_PY"
