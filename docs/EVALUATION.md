# Evaluation protocol

[AppliancePlan, Section 6.2.1](https://arxiv.org/html/2608.15863v1#S6.SS2.SSS1) defines the tracks. [RealAppliance, Section 4.1](https://arxiv.org/abs/2512.00287) defines the underlying tasks. For details such as normalization and denominators we use the [public benchmark revision fb7bd3c](https://github.com/gaoyz1235/RealAppliance/tree/fb7bd3c6ad7e26472d89719efe55d281cff8c528). Published results in the README are quoted from the paper. Running the bundled examples cannot reproduce those numbers.

## Open-loop planning

Follow [Task 2](https://github.com/gaoyz1235/RealAppliance/blob/fb7bd3c6ad7e26472d89719efe55d281cff8c528/benchmark_task2.py). Put one atomic action per line. Blank lines and Markdown fences are ignored. Both metrics lowercase actions, normalize full-width commas and remove whitespace. All arguments count.

- Completion is the number of correct actions at matching positions divided by the reference length, averaged over tasks. If steps 1 and 3 match in a three-step plan, completion is 2/3.
- Success requires equal sequence lengths and every step to match. Appending an extra step to a perfect plan yields completion 1 and success 0.

The report preserves the field names `step_match` and `exact_match`. Previous releases stopped at the first mismatch for step match. Re-score saved predictions before comparing runs.

## Part grounding

[Task 3](https://github.com/gaoyz1235/RealAppliance/blob/fb7bd3c6ad7e26472d89719efe55d281cff8c528/benchmark_task3.py) evaluates one box per query. Compute IoU on the shared xyxy grid before rounding for visualization. Missing, inverted, degenerate and wrong-type predictions contribute zero. An invalid reference stops the run. The primary mean and IoU ≥ 0.5 success rate include all box queries. The valid-only mean is diagnostic. Point queries use a separate denominator.

The paper also reports mAP@0.5. The public Task 3 script provides threshold success and IoU without specifying the confidence ranking and class grouping used for paper mAP. This release offers an explicitly labeled diagnostic when every box query supplies a `part_name` and every valid prediction has a confidence. New runs use mean generated-token log probability as the score. For each part, rank one detection per query, group ties, mark IoU ≥ 0.5 as a hit and integrate the all-points precision envelope. Average AP across parts. Missing detections remain in the recall denominator. We omit the diagnostic when ranking information is unavailable. Do not equate this diagnostic or the threshold hit rate with the published mAP.

## Closed-loop and sequential runs

A closed-loop offline example supplies one corrective reference, plus the current observation, task, initial plan, history and available actions in its input. The offline evaluator compares the first predicted action including all arguments. This is a strict text diagnostic. The [Task 4 simulator example](https://github.com/gaoyz1235/RealAppliance/blob/fb7bd3c6ad7e26472d89719efe55d281cff8c528/benchmark_task4_example.py) checks execution effects for controls such as presses and rotations. There is no general rule allowing the middle argument of every three-argument action to be discarded.

Use [the interactive demo](../eval/demo.py) to generate a plan, record actions actually executed and supply fresh observations. For sequential evaluation, obtain outcomes from the simulator or an independent observer. The following example shows the execution log schema, with one JSON object per episode.

```json
{"id":"oven-01","completed_steps":3,"total_steps":4,"success":false,"correction_success":[true,false]}
```

```bash
python eval/execution.py /path/to/episodes.jsonl
```

Record an outcome for every evaluated corrective step using the execution protocol, including failures. The tool averages completed fractions across episodes and reports the fraction of successful episodes. Step-wise success pools observed correction outcomes, returning null if none are available. The input must already contain measured outcomes. The tool cannot determine hardware state from generated text. Official runs still require benchmark assets, fixed disturbances, execution infrastructure and, for physical experiments, a robot with a suitable controller.

## Auxiliary page classification

The binary page diagnostic accepts explicit yes/no decisions and standalone product overview labels. A leading negative decision takes precedence over keywords in an explanation. Unrecognized responses are reported separately and count as incorrect. A missing or ambiguous reference is an input error. The page-level confusion matrix is distinct from the benchmark's per-manual retrieval task.

## Migrating prior runs

To recompute reports from existing prediction shards, run the following command for each task with its matching script and directory.

```bash
python eval/aggregate_eval_results.py --test_script test.py \
  --result_dir "$EVAL_OUT/plan" --test_data_path "$EVAL_ROOT/plan_test" \
  --model_name "$MODEL_PATH"
```

Use a copy if you need to retain the old reports. Old box records retain their original per-box IoU. Rerun inference for new coordinates or missing confidence scores. The script re-parses stored raw page answers when present. Never mix prediction shards from different runs.
