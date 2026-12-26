# Environment and distributed execution

Run commands from the repository root. Use Python 3.11 and separate environments for [training](../requirements-train.txt) and [inference](../requirements-infer.txt). The GPU path targets Linux with NVIDIA drivers compatible with your PyTorch and vLLM builds. The release pins PyTorch 2.5.1, torchvision 0.20.1 and Transformers 4.49.0. The inference environment adds vLLM 0.7.3.

## Verify the environments

Follow the [installation steps](../README.md#demo) first. With both environments installed, check imports before reserving training resources.

```bash
conda activate flywheel-infer
python -m pip check
python -c 'import vllm, torch; print(vllm.__version__, torch.cuda.device_count())'
export INFER_PYTHON="$(command -v python)"

conda activate flywheel-train
python -m pip check
python -c 'import src.train.train_sft, torch; print(torch.cuda.device_count())'
```

Use a GPU that supports BF16 and TF32 for the training recipe. Evaluation uses one model replica per visible GPU, so each device must fit the model and its context. Files are assigned round-robin. A single annotation file uses one GPU. Set `CUDA_VISIBLE_DEVICES` before launch to select devices.

## Training configuration

Set `MAX_SEQ_LENGTH` to change the SFT token budget (default 32768) for training and validation. The budget includes system text and expanded visual tokens. Only the final answer can be truncated. If the complete prompt plus one target token cannot fit, reduce the image resolution or increase the budget. Each independent batch recomputes multimodal positions. Cached decoding can reuse a position offset within one generation.

| Setting | Default or purpose |
| --- | --- |
| `MODEL_PATH` | Required checkpoint directory or Hub model ID |
| `IMAGE_PATH` | Image root, defaults to `ROOT_PATH` |
| `WORK_ROOT`, `EXP_NAME` | Experiment directory is `$WORK_ROOT/$EXP_NAME`. Default experiment name is `demo-exp` |
| `GLOBAL_BATCH_SIZE`, `BATCH_PER_DEVICE` | 512 and 4. Eight GPUs give 16 accumulation steps |
| `NUM_DEVICES` | Detected GPU count or total hostfile slots. An explicit value must match |
| `BATCH_PER_DEVICE_EVAL` | 1 for validation loss |
| `NUM_TRAIN_EPOCHS`, `MAX_ITERATIONS` | 1 epoch per round, 1 round. Each round starts from `MODEL_PATH` |
| `CHECKPOINT_SELECTION` | `latest` selects the highest step. `best_eval_loss` selects the lowest recorded validation loss among saved steps |
| `DEEPSPEED_CONFIG` | [ZeRO-3](../configs/zero3.json) |
| `DISABLE_FLASH_ATTN2` | `True` selects SDPA. Set to `False` only after installing a compatible FlashAttention 2 build |
| `INFER_PYTHON` | Absolute path to the inference interpreter for post-training tasks. Defaults to the active Python |
| `ENABLE_DATA_ENHANCEMENT` | 0. Set to 1 for [between-round sampling](../optional/data_enhancement/README.md) |

Lower the per-device batch size if memory is limited. The target global batch must be divisible by the number of GPUs times the per-device batch. Use a new experiment name for each run. The launcher refuses to mix new models with existing outputs. Epoch checkpoints save model weights only.

The SFT recipe uses Liger kernels. Quantized training requires a compatible bitsandbytes build. The optional Gradio demo and mathematical reward examples require Gradio and math-verify, respectively.

## Multi-node execution

For distributed training, launch once on the coordinator with `HOSTFILE=/path/to/hosts bash scripts/train_flywheel.sh`. Supply a DeepSpeed hostfile with one line such as `worker01 slots=8` per machine. Configure connectivity, shared paths and identical training environments beforehand. The launcher's optional post-training evaluation runs on the coordinator.

For distributed offline evaluation, start one process per node with distinct zero-based ranks. The following example uses two nodes and shared directories. Both nodes must see identical annotations. Set `NODE_RANK` to 0 on one and 1 on the other.

```bash
python eval/test.py --model_name "$MODEL_PATH" --root_path "$IMAGE_PATH" \
  --data_path "$EVAL_ROOT/plan_test" --result_dir "$EVAL_OUT/plan" \
  --total_nodes 2 --node_rank "$NODE_RANK" --multi_node
```

When both commands succeed, aggregate once on the coordinator. Passing the annotation directory enables shard and sample count checks.

```bash
python eval/aggregate_eval_results.py --test_script test.py \
  --test_data_path "$EVAL_ROOT/plan_test" --result_dir "$EVAL_OUT/plan" \
  --model_name "$MODEL_PATH"
```

The other task entry points accept the same options. Start in a fresh directory after a failed run. An existing shard can otherwise represent a partial prediction file.
