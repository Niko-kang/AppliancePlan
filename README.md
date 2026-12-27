<div align="center">

# AppliancePlan

### Scaling Manual-Grounded Appliance Manipulation with Data Synthesis and Unified Planning

**ACM Multimedia 2026**

Yuxing Long<sup>*</sup>, Lei Kang<sup>*</sup>, Ziyan Yu, Yuzheng Gao, Bin Cheng, Jiyao Zhang,  
Xiaoqi Li, Haolin Yang, Dongjiang Li, Hui Shen, Hao Dong<sup>†</sup>

<sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding author

[**Project & videos**](https://niko-kang.github.io/UseAppliance/) · [**Paper**](https://arxiv.org/abs/2608.15863) · [**ACM**](https://doi.org/10.1145/3767308.3836196) · [**PDF**](docs/paper/AppliancePlan_MM26.pdf) · [**Weights**](https://huggingface.co/NikolaKang/AppliancePlan)

</div>

How can a robot use an unfamiliar appliance by reading its manual? **AppliancePlan** takes manual pages, visual observations and a task instruction as input. A single Qwen2.5-VL-7B model locates controls, predicts a sequence of actions and adjusts the next action when the observed state differs from the plan.

![A robot turns a microwave dial to a target angle and operates a touch panel.](docs/paper/controls.jpg)

*Dial and touch-panel control ([Figure 1, top rows](docs/paper/AppliancePlan_MM26.pdf#page=2)).*

[Download weights](#download-weights) | [Evaluation](#evaluation) | [Citation](#citation)

## Download weights

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) with an account that has access to the [AppliancePlan checkpoint](https://huggingface.co/NikolaKang/AppliancePlan). If you already have the weights, set `MODEL_PATH` to your local checkpoint directory and skip the download.

```bash
export MODEL_PATH="$HOME/models/AppliancePlan"
hf auth login
hf download NikolaKang/AppliancePlan --local-dir "$MODEL_PATH"
```

## Evaluation

### Set up the environment

Use Linux with an NVIDIA GPU. Run the following commands in the same shell so that `MODEL_PATH` stays set.

```bash
git clone https://github.com/Niko-kang/AppliancePlan.git
cd AppliancePlan
conda create -n flywheel-infer python=3.11 -y
conda activate flywheel-infer
python -m pip install -r requirements-infer.txt
```

### Run offline evaluation

The benchmark images and annotations are distributed separately. Set `IMAGE_PATH` to the root directory for relative image paths in your annotations. Set `EVAL_ROOT` to the directory containing the task folders described in the [annotation guide](examples/DATA_FORMAT.md).

The command below runs all four evaluators. Omit the `--*_data` arguments for tasks you want to skip.

```bash
export IMAGE_PATH=/path/to/benchmark/images
export EVAL_ROOT=/path/to/benchmark/annotations
export EVAL_OUT="$PWD/eval_outputs/$(date +%Y%m%d-%H%M%S)"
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

### Inspect predictions and metrics

Each task directory contains prediction shards, a merged JSONL file and a text report. See the [evaluation protocol](docs/EVALUATION.md) for metric definitions and instructions for re-scoring saved predictions.

### Sequential evaluation

![A robot revises its next action after a person opens an appliance door or presses a button.](docs/paper/adjustments.jpg)

*The robot updates its plan after an unexpected door or button interaction ([Figure 1, bottom rows](docs/paper/AppliancePlan_MM26.pdf#page=2)).*

For sequential evaluation, [execution metrics](eval/execution.py) require observed outcomes from a simulator or robot. Record each episode in the [execution log format](docs/EVALUATION.md#closed-loop-and-sequential-runs), then run the following command.

```bash
python eval/execution.py /path/to/episodes.jsonl
```

## Citation

If you use AppliancePlan in your research, please cite the paper.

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

This work builds on [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Transformers](https://github.com/huggingface/transformers) and [vLLM](https://github.com/vllm-project/vllm). We thank the RealAppliance-Bench authors for the benchmark.

The code is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. The paper, datasets, model weights and third-party components retain their own terms.
