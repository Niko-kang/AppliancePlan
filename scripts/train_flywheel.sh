#!/usr/bin/env bash
# Launch once on the coordinator. DeepSpeed manages the training workers.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
: "${MODEL_PATH:?Set MODEL_PATH to a base model or checkpoint}"
ROOT_PATH="${ROOT_PATH:-$REPO_ROOT/..}"
IMAGE_PATH="${IMAGE_PATH:-$ROOT_PATH}"
WORK_ROOT="${WORK_ROOT:-$ROOT_PATH/Flywheel_Train}"
BASE_DIR="$WORK_ROOT/${EXP_NAME:-demo-exp}"
TRAIN_ENTRY="${TRAIN_ENTRY:-$REPO_ROOT/src/train/train_sft.py}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$REPO_ROOT/configs/zero3.json}"
MERGE_SCRIPT="${MERGE_SCRIPT:-$REPO_ROOT/tools/merge_train_data.py}"
MAX_ITERATIONS="${MAX_ITERATIONS:-1}"
ENABLE_DATA_ENHANCEMENT="${ENABLE_DATA_ENHANCEMENT:-0}"
CHECKPOINT_SELECTION="${CHECKPOINT_SELECTION:-latest}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-512}"
BATCH_PER_DEVICE="${BATCH_PER_DEVICE:-4}"
BATCH_PER_DEVICE_EVAL="${BATCH_PER_DEVICE_EVAL:-1}"
INFER_PYTHON="${INFER_PYTHON:-python}"
PYTHON_BIN="${PYTHON_BIN:-python}"

fail() { echo "Error: $*" >&2; exit 1; }
[[ -d "$IMAGE_PATH" ]] || fail "Image root does not exist: $IMAGE_PATH"
[[ -f "$TRAIN_ENTRY" && -f "$DEEPSPEED_CONFIG" ]] || fail "Missing training entry or DeepSpeed config"
[[ "$CHECKPOINT_SELECTION" =~ ^(latest|best_eval_loss)$ ]] || fail "Unknown checkpoint strategy"
[[ "$ENABLE_DATA_ENHANCEMENT" =~ ^[01]$ ]] || fail "Set ENABLE_DATA_ENHANCEMENT to 0 or 1"
[[ "${PET_NODE_RANK:-0}" == 0 ]] || fail "Run this launcher once on the coordinator"
if [[ "${PET_NNODES:-1}" != 1 && -z "${HOSTFILE:-}" ]]; then
  fail "Set HOSTFILE for multi-node training"
fi

launcher=(deepspeed)
if [[ -n "${HOSTFILE:-}" ]]; then
  [[ -r "$HOSTFILE" ]] || fail "Cannot read HOSTFILE"
  slots=$(awk '!/^[[:space:]]*(#|$)/ {if ($2 !~ /^slots=[0-9]+$/) exit 1; split($2,a,"="); n+=a[2]} END {print n+0}' "$HOSTFILE")
  launcher+=(--hostfile "$HOSTFILE")
else
  slots=$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')
fi
NUM_DEVICES="${NUM_DEVICES:-$slots}"
for value in "$MAX_ITERATIONS" "$NUM_TRAIN_EPOCHS" "$BATCH_PER_DEVICE" "$BATCH_PER_DEVICE_EVAL" "$GLOBAL_BATCH_SIZE" "$NUM_DEVICES"; do
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail "Batch, device, epoch and iteration counts must be positive integers"
done
[[ "$NUM_DEVICES" == "$slots" ]] || fail "NUM_DEVICES must match visible GPUs or hostfile slots ($slots)"
micro_batch=$((BATCH_PER_DEVICE * NUM_DEVICES))
(( GLOBAL_BATCH_SIZE % micro_batch == 0 )) || fail "GLOBAL_BATCH_SIZE must be divisible by $micro_batch"
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / micro_batch))
echo "Effective batch: $NUM_DEVICES x $BATCH_PER_DEVICE x $GRAD_ACCUM_STEPS = $GLOBAL_BATCH_SIZE"

evaluate() {
  local data="$1" script="$2" out="$3"
  [[ -d "$data" ]] || return 0
  if ! compgen -G "$data/*.json" >/dev/null && ! compgen -G "$data/*.jsonl" >/dev/null; then
    echo "Skipping empty optional evaluation split $data"
    return 0
  fi
  "$INFER_PYTHON" "$REPO_ROOT/eval/$script" --model_name "$checkpoint" \
    --data_path "$data" --root_path "$IMAGE_PATH" --result_dir "$run/$out" \
    2>&1 | tee "$run/log/$out.log"
}

for ((iteration=0; iteration<MAX_ITERATIONS; iteration++)); do
  run="$BASE_DIR/iteration_$iteration"
  [[ ! -e "$run/model" ]] || fail "Choose a new experiment. Model directory already exists: $run/model"
  mkdir -p "$run/log"
  "$PYTHON_BIN" "$MERGE_SCRIPT" --input_dir "$run/Train_data" --output_file "$run/train.json"
  "$PYTHON_BIN" "$MERGE_SCRIPT" --input_dir "$run/Test_data" --output_file "$run/test.json"
  "${launcher[@]}" "$TRAIN_ENTRY" \
    --use_liger True --deepspeed "$DEEPSPEED_CONFIG" --model_id "$MODEL_PATH" \
    --data_path "$run/train.json" --valid_path "$run/test.json" --image_folder "$IMAGE_PATH" \
    --max_seq_length "${MAX_SEQ_LENGTH:-32768}" --remove_unused_columns False --freeze_vision_tower True --freeze_llm False --freeze_merger False \
    --bf16 True --fp16 False --disable_flash_attn2 "${DISABLE_FLASH_ATTN2:-True}" \
    --output_dir "$run/model" --num_train_epochs "$NUM_TRAIN_EPOCHS" \
    --per_device_train_batch_size "$BATCH_PER_DEVICE" --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
    --image_min_pixels $((512 * 28 * 28)) --image_max_pixels $((1280 * 28 * 28)) \
    --learning_rate 1e-5 --merger_lr 1e-5 --vision_lr 2e-6 --weight_decay 0.1 \
    --warmup_ratio 0.003 --lr_scheduler_type cosine --logging_steps 1 --tf32 True \
    --gradient_checkpointing True --report_to tensorboard --lazy_preprocess True \
    --save_strategy epoch --save_only_model True --save_total_limit 50 \
    --metric_for_best_model eval_loss --dataloader_num_workers 8 --eval_strategy epoch \
    --per_device_eval_batch_size "$BATCH_PER_DEVICE_EVAL" 2>&1 | tee "$run/log/train.txt"

  checkpoint=$("$PYTHON_BIN" "$REPO_ROOT/tools/select_checkpoint.py" "$run/model" "$CHECKPOINT_SELECTION")
  printf '%s\n' "$checkpoint" | tee "$run/selected_checkpoint.txt"
  for task in plan bbox keypage close_loop; do
    prefix="${task}_"
    suffix="_$task"
    if [[ "$task" == plan ]]; then prefix=""; suffix=""; fi
    evaluate "$run/${task}_test" "test$suffix.py" "${prefix}result"
    evaluate "$BASE_DIR/real_${prefix}test_data" "test$suffix.py" "real_${prefix}result"
  done
  if [[ -d "$run/result" ]]; then
    "$PYTHON_BIN" "$REPO_ROOT/eval/error_analysis.py" "$run/result" "$run/log" "$iteration"
  fi

  if (( iteration + 1 < MAX_ITERATIONS )); then
    next="$BASE_DIR/iteration_$((iteration+1))"
    mkdir "$next" || fail "Next round already exists: $next"
    for dir in "$run/Train_data" "$run/Test_data" "$run/"*_test "$run/"data_enhancement*; do
      if [[ -d "$dir" ]]; then cp -R "$dir" "$next/"; fi
    done
    if [[ "$ENABLE_DATA_ENHANCEMENT" == 1 ]]; then
      for task in plan bbox keypage close_loop; do
        prefix="${task}_"
        suffix="_$task"
        if [[ "$task" == plan ]]; then prefix=""; suffix=""; fi
        if [[ -d "$run/${prefix}result" && -d "$run/data_enhancement$suffix" ]]; then
          "$PYTHON_BIN" "$REPO_ROOT/optional/data_enhancement/data_enhancement$suffix.py" \
            "$run/log" "$next/Train_data" "$run/${prefix}result" "$iteration" \
            2>&1 | tee "$run/log/${prefix}enhancement.log"
        fi
      done
    fi
  fi
done
