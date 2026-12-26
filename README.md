<div align="center">

# AppliancePlan

### Scaling Manual-Grounded Appliance Manipulation with Data Synthesis and Unified Planning

**ACM Multimedia 2026**

Yuxing Long<sup>*</sup>, Lei Kang<sup>*</sup>, Ziyan Yu, Yuzheng Gao, Bin Cheng, Jiyao Zhang,  
Xiaoqi Li, Haolin Yang, Dongjiang Li, Hui Shen, Hao Dong<sup>†</sup>

<sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author

[**Project & videos**](https://niko-kang.github.io/UseAppliance/) · [**Paper**](https://arxiv.org/abs/2608.15863) · [**ACM**](https://doi.org/10.1145/3767308.3836196) · [**PDF**](docs/paper/AppliancePlan_MM26.pdf) · [**Weights**](https://huggingface.co/NikolaKang/AppliancePlan) · [**Dataset**](https://huggingface.co/datasets/NikolaKang/UseAppliance)

</div>

How can a robot use an unfamiliar appliance by reading its manual? **AppliancePlan** takes manual pages, visual observations and a task instruction as input. A single Qwen2.5-VL-7B model locates controls, predicts a sequence of actions and adjusts the next action when the observed state differs from the plan.

![AppliancePlan model inputs, training objectives and action predictions](https://raw.githubusercontent.com/Niko-kang/UseAppliance/48fc982c3c2fa1aa369c95cfcd1b55311c96ac77/assets/figures/fig4-applianceplan.png)

**MAGE** builds a hierarchical graph of appliance parts, states and actions from each manual. The resulting **UseAppliance** dataset covers 22 categories with more than 89,000 part boxes, 53,000 task–plan pairs and 33,000 recovery steps. This repository contains the training and offline evaluation code, format examples and tests. The MAGE collection pipeline, benchmark splits and robot controller are separate from this release.

[Quick start](#quick-start) · [Data and weights](#data-and-weights) · [Demo](#demo) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

## Results

Selected results from [Section 6 of the paper](https://arxiv.org/html/2608.15863v1). All values are percentages. The training set and RealAppliance-Bench are disjoint.

| Evaluation | Metric | AppliancePlan | Comparison |
| --- | --- | ---: | ---: |
| Part grounding | IoU / mAP@0.5 | **22.96 / 22.24** | 10.60 / 12.10 (ApBot) |
| Open-loop planning | Task completion / success | **47.86 / 31.36** | 4.36 / 2.68 (best baseline) |
| Closed-loop adjustment | Step-wise success | **37.12** | 31.73 (Gemini 2.5 Pro) |
| Sequential planning and adjustment | Task completion / success | **44.59 / 28.07** | 5.84 / 4.08 (Qwen3-VL 235B Instruct) |
| Real robot, six appliances | Task completion / success | **49.87 / 40.00** | 19.35 / 3.33 (GPT-5) |

The offline scripts score predictions against supplied annotations. Sequential evaluation also requires online state feedback. The real-robot results come from 10 tasks per appliance on physical hardware.

## Quick start

Use Python 3.11. The following check uses the standard library and the three bundled training examples.

```bash
git clone https://github.com/Niko-kang/AppliancePlan.git
cd AppliancePlan
export REPO_ROOT="$PWD"
export WORK_ROOT="$(dirname "$REPO_ROOT")/Flywheel_Train"
python tools/merge_train_data.py --input_dir examples --output_file "$WORK_ROOT/examples.json"
```

Expect `3 files -> 3 samples`. The three format examples use placeholders. The [inference demo](#demo) includes a real appliance photograph. See the [annotation guide](examples/DATA_FORMAT.md) for the reference format expected by each evaluator.

To run the CPU regression tests, install the small test dependencies. The tests simulate vLLM generation and the DeepSpeed launcher. [CI](.github/workflows/ci.yml) additionally runs tiny, randomly initialized Qwen2-VL and Qwen2.5-VL networks on CPU when PyTorch and Transformers 4.49.0 are installed.

```bash
python -m pip install numpy pillow tqdm
python -m unittest discover -s tests -v
```

## Data and weights

| Resource | Use | Access |
| --- | --- | --- |
| [AppliancePlan](https://huggingface.co/NikolaKang/AppliancePlan) | Evaluate the fine-tuned checkpoint | Download with a Hub account that has access |
| [UseAppliance](https://huggingface.co/datasets/NikolaKang/UseAppliance) | Train on manual pages and task annotations | Private dataset, authorization required |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Initialize supervised fine-tuning | Base model terms apply |

From the repository root, set the following paths. If you already have local copies, point the variables to them and skip the corresponding downloads.

```bash
export MODEL_PATH="$(dirname "$REPO_ROOT")/AppliancePlan-Model"
export IMAGE_PATH="$(dirname "$REPO_ROOT")/UseAppliance"
```

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed, use an authorized account. Download only the resources you need.

```bash
hf auth login
hf download NikolaKang/AppliancePlan --local-dir "$MODEL_PATH"
hf download NikolaKang/UseAppliance --repo-type dataset --local-dir "$IMAGE_PATH"
tar -xf "$IMAGE_PATH/images.tar" -C "$IMAGE_PATH"
```

Check that the training annotations are under `$IMAGE_PATH/Train_data` and that relative image paths resolve under `$IMAGE_PATH`. Provide held-out task annotations separately for benchmark evaluation.

## Demo

Use a Linux machine with NVIDIA GPUs. Each worker loads one copy of the model. Use separate environments for inference and training. See [environment and distributed setup](docs/ENVIRONMENT.md) for details.

```bash
conda create -n flywheel-infer python=3.11 -y
conda activate flywheel-infer
python -m pip install -r requirements-infer.txt
export INFER_PYTHON="$(command -v python)"
```

Run one prediction using the [espresso machine and panel diagram](examples/images/espresso.jpg) from our [public robot demonstration](https://github.com/Niko-kang/UseAppliance/blob/48fc982c3c2fa1aa369c95cfcd1b55311c96ac77/assets/videos/robot-touch-poster.jpg). The command prints a model-generated plan. Only a checkpoint and the inference environment are needed.

```bash
CUDA_VISIBLE_DEVICES=0 python eval/demo.py --model_name "$MODEL_PATH"
```

For your own task, add `--image observation.jpg --manual page.png --task "Your instruction"`. Repeat `--manual` for multiple pages. Add `--interactive` to enter executed actions and new observation paths for sequential corrections. The demo has no actuator interface.

## Evaluation

See the [evaluation protocol](docs/EVALUATION.md) for the mapping to paper metrics, execution logs and how to re-score older runs. Use the inference environment above.

Point `EVAL_ROOT` to your held-out annotations. Pass only the tasks you have prepared. Use a fresh output directory for each run.

```bash
export EVAL_ROOT=/path/to/held-out
export EVAL_OUT="$WORK_ROOT/eval/$(date +%Y%m%d-%H%M%S)"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_all_evals_single_node.sh \
  --model_path "$MODEL_PATH" --root_path "$IMAGE_PATH" --out_dir "$EVAL_OUT" \
  --plan_data "$EVAL_ROOT/plan_test" --bbox_data "$EVAL_ROOT/bbox_test" \
  --keypage_data "$EVAL_ROOT/keypage_test" --close_loop_data "$EVAL_ROOT/close_loop_test"
```

| Output directory | Evaluator | What to inspect |
| --- | --- | --- |
| `plan/` | [Open-loop planning](eval/test.py) | Task success and mean fraction of reference steps correct at matching positions |
| `bbox/` | [Part grounding](eval/test_bbox.py) | IoU, center distance, point hits and overlays |
| `keypage/` | [Manual page classification](eval/test_keypage.py) | Accuracy, precision, recall, F1 and confusion matrix |
| `close_loop/` | [Closed-loop adjustment](eval/test_close_loop.py) | Strict offline next-action match across all arguments |

Each task writes prediction shards, a merged JSONL file and a text report. Grounding reports distinguish valid box pairs from unscored samples. Invalid boxes contribute zero to mean IoU. Threshold hit rate and optional confidence-ranked diagnostic mAP are reported separately. The paper’s exact mAP ranking convention is unspecified in the public benchmark. The key-page evaluator is an auxiliary diagnostic.

[Execution metrics](eval/execution.py) use observed simulator or robot outcomes to calculate task completion, success and step-wise correction success. See the [log format](docs/EVALUATION.md#closed-loop-and-sequential-runs).

## Training

The paper reports 96 H200 GPU-hours with a frozen vision encoder, global batch size 512, learning rate 1e-5, cosine decay, BF16 and DeepSpeed ZeRO-3. The launcher trains the language model and vision-language merger. It defaults to one epoch and one round. See [training configuration](docs/ENVIRONMENT.md#training-configuration) for overrides.

```bash
conda create -n flywheel-train python=3.11 -y
conda activate flywheel-train
python -m pip install -r requirements-train.txt
python -c "import src.train.train_sft"
```

Prepare disjoint training and validation splits. The following **development split** holds out 5% of the downloaded training samples. Use your established split for a controlled comparison. Keep RealAppliance-Bench separate from both directories.

```bash
export EXP_NAME=demo-exp
export RUN_DIR="$WORK_ROOT/$EXP_NAME/iteration_0"
python tools/merge_train_data.py --input_dir "$IMAGE_PATH/Train_data" \
  --output_file "$WORK_ROOT/$EXP_NAME/source.json"
python eval/split_train_data.py --input_file "$WORK_ROOT/$EXP_NAME/source.json" \
  --train_output "$RUN_DIR/Train_data/train.json" \
  --test_output "$RUN_DIR/Test_data/validation.json" --test_ratio 0.05 --seed 42
```

Launch from the repository root. This command starts from the base model and keeps the evaluation checkpoint path unchanged in the parent shell.

```bash
MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct bash scripts/train_flywheel.sh
cat "$RUN_DIR/selected_checkpoint.txt"
```

The launcher saves checkpoints under `$RUN_DIR/model` and logs under `$RUN_DIR/log`. Optional task directories trigger evaluation with `INFER_PYTHON`. [Between-round sampling](optional/data_enhancement/README.md) is disabled by default. The supervised path above is the release recipe. The DPO and GRPO modules are experimental.

## Citation

If you use AppliancePlan or UseAppliance in your research, please cite the paper.

```bibtex
@inproceedings{long2026applianceplan,
  title     = {Scaling Manual-Grounded Appliance Manipulation with Data Synthesis and Unified Planning},
  author    = {Long, Yuxing and Kang, Lei and Yu, Ziyan and Gao, Yuzheng and Cheng, Bin
               and Zhang, Jiyao and Li, Xiaoqi and Yang, Haolin and Li, Dongjiang
               and Shen, Hui and Dong, Hao},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
  address   = {Rio de Janeiro, Brazil},
  publisher = {ACM},
  doi       = {10.1145/3767308.3836196},
  url       = {https://doi.org/10.1145/3767308.3836196}
}
```

## Acknowledgments and license

This work builds on [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Transformers](https://github.com/huggingface/transformers), [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) and [vLLM](https://github.com/vllm-project/vllm). We thank the RealAppliance-Bench authors for the benchmark.

The code is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The paper, datasets, model weights and third-party components retain their own terms.
