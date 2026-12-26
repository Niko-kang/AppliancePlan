# Annotation format

## Training

Use a JSON array of sample objects or one object per line in JSONL. The [merge utility](../tools/merge_train_data.py) reads top-level files in sorted order. Write its output outside the input directory.

Each image sample contains an `image` path or a list of paths in observation order, plus alternating `human` and `gpt` turns in `conversations`. Put one `<image>` token per image in the question for supervised training. Use `id` to trace predictions back to annotations.

```json
[
  {
    "id": "example_plan_001",
    "image": ["examples/images/demo_page.png"],
    "conversations": [
      {"from": "human", "value": "<image>\nTurn on the appliance."},
      {"from": "gpt", "value": "press(power)"}
    ]
  }
]
```

This example illustrates syntax. The format samples use placeholder PNGs. The espresso demo uses a real photograph. Set `IMAGE_PATH="$PWD"` at the repository root for these paths. For your dataset, use the directory containing the referenced image tree. Absolute paths are preserved.

| Bundled file | Training target |
| --- | --- |
| [sample_bbox.json](sample_bbox.json) | Name a part from a crop and box |
| [sample_keypage.json](sample_keypage.json) | Classify a manual page |
| [sample_closeloop.json](sample_closeloop.json) | Describe an observed state |

## Offline evaluation

Use a separate directory per task. Supply a nonempty JSON array or JSONL file with exactly one question and one reference per sample. Use unique filename stems. Planning reports group names such as `001_oven_en.json` by appliance type. Images and optional masks resolve against `--root_path`. The evaluator supplies the images to the processor, so the question may omit image markers.

| Directory | Reference example | Interpretation |
| --- | --- | --- |
| `plan_test` | `open(door)\nclose(door)` | Ordered atomic actions. Step match credits every correct position |
| `bbox_test` | `{"bbox_2d":[10,10,40,40]}` | One xyxy box in the resized coordinate system of the last image. Point lists such as `[[12,18],[25,30]]` are scored separately |
| `keypage_test` | `yes` or `no` | A positive page introduces the appliance components |
| `close_loop_test` | `press(power)` | One corrective action. The offline comparator checks every argument |

IoU uses the common resized grid. For overlays, both reference and predicted coordinates are mapped back to the source resolution by [test_bbox.py](../eval/test_bbox.py). Use `mask_path` for an optional point-evaluation mask. A part name or a state such as `closed` is a training label and cannot serve as a coordinate or action reference.

For the optional ranked grounding diagnostic, include a consistent target class in `part_name` on each box query. See the [metric definitions](../docs/EVALUATION.md).

## On-disk layout

```text
$WORK_ROOT/$EXP_NAME/
  iteration_0/
    Train_data/                training JSON or JSONL
    Test_data/                 validation loss only
    plan_test/                 optional offline annotations
    bbox_test/
    keypage_test/
    close_loop_test/
    data_enhancement*/         optional training pools
  real_test_data/              optional held-out planning annotations
  real_bbox_test_data/
  real_keypage_test_data/
  real_close_loop_test_data/
```

See [training](../README.md#training) to prepare the initial split. Keep held-out benchmarks outside training and augmentation pools.
