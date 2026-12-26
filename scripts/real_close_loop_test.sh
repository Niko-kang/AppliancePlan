#!/usr/bin/env bash
# Real close-loop evaluation
# Edit the configuration block below before running.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVAL_DIR="${REPO_ROOT}/eval"

# Override these variables or add matching model/output pairs to the arrays.
MODEL_PATHS=("${MODEL_PATH:?Set MODEL_PATH to a checkpoint}")
RESULT_DIRS=("${RESULT_DIR:?Set RESULT_DIR to a new output directory}")
: "${ROOT_PATH:?Set ROOT_PATH to the image root}"
: "${REAL_TEST_DATA_PATH:?Set REAL_TEST_DATA_PATH to the annotation directory}"

if [[ ${#MODEL_PATHS[@]} -ne ${#RESULT_DIRS[@]} ]]; then
  echo "Provide one output directory per model." >&2
  exit 2
fi
for i in "${!MODEL_PATHS[@]}"; do
  out="${RESULT_DIRS[$i]}"
  mkdir -p "$out"
  "${PYTHON_BIN:-python}" "$EVAL_DIR/test_close_loop.py" \
    --model_name "${MODEL_PATHS[$i]}" --root_path "$ROOT_PATH" \
    --data_path "$REAL_TEST_DATA_PATH" --result_dir "$out" \
    2>&1 | tee "$out/eval-$(date +%Y%m%d_%H%M%S).log"
done
