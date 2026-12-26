#!/usr/bin/env bash
# Single-node one-shot evaluation runner:
#   open-loop(plan) + close-loop + bbox + keypage
#
# It runs each test script into its own subdirectory under OUT_DIR, then
# uses aggregate_eval_results.py to produce merged files / summary reports.
#
# Example:
#   bash run_all_evals_single_node.sh \
#     --model_path /abs/path/to/checkpoint \
#     --root_path  /path/to/workspace \
#     --plan_data  /abs/path/to/plan_test_dir \
#     --close_loop_data /abs/path/to/close_loop_test_dir \
#     --bbox_data  /abs/path/to/bbox_test_dir \
#     --keypage_data /abs/path/to/keypage_test_dir \
#     --out_dir    /abs/path/to/eval_out
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<'EOF'
Usage:
  bash run_all_evals_single_node.sh \
    --model_path PATH \
    --root_path  PATH \
    --out_dir    PATH \
    [--plan_data PATH] \
    [--close_loop_data PATH] \
    [--bbox_data PATH] \
    [--keypage_data PATH]

Notes:
  - Each *_data must be a directory containing test files expected by the corresponding test_*.py.
  - Omit unused tasks. A requested task must have annotations.
  - Each task writes its reports and predictions under:
      OUT_DIR/
        plan/
        close_loop/
        bbox/
        keypage/
EOF
}

MODEL_PATH=""
ROOT_PATH="${ROOT_PATH:-}"
OUT_DIR=""
PLAN_DATA=""
CLOSE_LOOP_DATA=""
BBOX_DATA=""
KEYPAGE_DATA=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_path) MODEL_PATH="${2:-}"; shift 2 ;;
    --root_path) ROOT_PATH="${2:-}"; shift 2 ;;
    --out_dir) OUT_DIR="${2:-}"; shift 2 ;;
    --plan_data) PLAN_DATA="${2:-}"; shift 2 ;;
    --close_loop_data) CLOSE_LOOP_DATA="${2:-}"; shift 2 ;;
    --bbox_data) BBOX_DATA="${2:-}"; shift 2 ;;
    --keypage_data) KEYPAGE_DATA="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${MODEL_PATH}" || -z "${ROOT_PATH}" || -z "${OUT_DIR}" ]]; then
  echo "[ERROR] --model_path, --root_path, --out_dir are required" >&2
  usage
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVAL_DIR="${REPO_ROOT}/eval"
mkdir -p "${OUT_DIR}"

if [[ -z "${PLAN_DATA}${KEYPAGE_DATA}${BBOX_DATA}${CLOSE_LOOP_DATA}" ]]; then
  echo "Specify at least one task directory." >&2
  exit 2
fi

run_task() {
  local task="$1" script="$2" data="$3" out="${OUT_DIR}/$1"
  [[ -n "$data" ]] || return 0
  [[ -d "$data" ]] || { echo "Missing $task annotations: $data" >&2; return 1; }
  mkdir -p "$out"
  # The evaluator validates every shard and aggregates once after all workers exit.
  "${PYTHON_BIN}" "${EVAL_DIR}/$script" --model_name "$MODEL_PATH" \
    --root_path "$ROOT_PATH" --data_path "$data" --result_dir "$out" \
    2>&1 | tee "$out/$task-$(date +%Y%m%d_%H%M%S).log"
}

run_task keypage test_keypage.py "$KEYPAGE_DATA"
run_task plan test.py "$PLAN_DATA"
run_task bbox test_bbox.py "$BBOX_DATA"
run_task close_loop test_close_loop.py "$CLOSE_LOOP_DATA"
echo "Reports saved under $OUT_DIR"
