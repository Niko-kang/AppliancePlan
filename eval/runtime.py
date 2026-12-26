"""Shared input validation and GPU scheduling for the four evaluators."""

import argparse
import importlib
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from actions import parse_plan

MODULES = {
    "plan": "test",
    "bbox": "test_bbox",
    "close_loop": "test_close_loop",
    "keypage": "test_keypage",
}


def devices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        import torch

        ids = [str(i) for i in range(torch.cuda.device_count())]
    else:
        ids = [s.strip() for s in visible.split(",")]
    if not ids or any(s in ("", "-1") for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expose at least one GPU and list each device only once.")
    return ids


def process_images(img_paths):
    """Decode every image. A missing or corrupt observation invalidates a run."""
    from PIL import Image

    images = []
    for path in img_paths:
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    return images, [image.size for image in images]


def input_files(path):
    if path.is_file() and path.suffix == ".txt":
        files = [
            Path(line.strip()) for line in path.read_text().splitlines() if line.strip()
        ]
    else:
        files = sorted([*path.glob("*.json"), *path.glob("*.jsonl")])
    if not files:
        raise ValueError(f"No JSON or JSONL annotations in {path}")
    if len(set(f.stem for f in files)) != len(files):
        raise ValueError(
            "Each input file must have a unique stem to avoid overwriting predictions."
        )
    return files


def load_samples(path, root):
    with path.open(encoding="utf-8") as f:
        rows = (
            [json.loads(line) for line in f if line.strip()]
            if path.suffix == ".jsonl"
            else json.load(f)
        )
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty list of evaluation samples")
    for i, row in enumerate(rows, 1):
        paths = row.get("image")
        if isinstance(paths, str):
            paths = [paths]
        if not paths or not isinstance(paths, list):
            raise ValueError(f"{path}, sample {i}: missing image paths")
        row["image"] = [str((root / p).resolve(strict=True)) for p in paths]
        mask = row.get("mask_path") or row.get("mask")
        if mask:
            parent = Path(row["image"][0]).parent
            candidates = [
                root / mask,
                root / "masks" / mask,
                Path(str(parent).replace("/images", "/masks")) / mask,
                parent.parent / "masks" / mask,
            ]
            row["mask_path"] = str(
                next((p for p in candidates if p.is_file()), candidates[0]).resolve(
                    strict=True
                )
            )
        turns = row.get("conversations", [])
        if len(turns) != 2 or any(
            t.get("from") != role or not t.get("value", "").strip()
            for t, role in zip(turns, ("human", "gpt"))
        ):
            raise ValueError(
                f"{path}, sample {i}: expected one human question and one gpt reference"
            )
    return rows


def run_worker(task, args, gpu, paths):
    # Import CUDA libraries only after binding the spawned process to its device.
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    from transformers import AutoProcessor
    from vllm import LLM

    module = importlib.import_module(MODULES[task])
    options = {"tensor_parallel_size": 1, "limit_mm_per_prompt": {"image": 25}}
    if task == "keypage":
        options = {"gpu_memory_utilization": 0.8, "max_model_len": 4096}
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = LLM(model=args.model_name, **options)
    for path in paths:
        rows = load_samples(path, args.root_path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = args.result_dir / f"{task}_{path.stem}_inference_{timestamp}.jsonl"
        if task in ("plan", "close_loop"):
            code, appliance, language = module.extract_file_info(path.name)
            for row in rows:
                row["file_info"] = dict(
                    filename=path.name,
                    code=code,
                    appliance_type=appliance,
                    language=language,
                )
            if any(
                not (actions := parse_plan(row["conversations"][1]["value"]))
                or (task == "close_loop" and len(actions) != 1)
                for row in rows
            ):
                raise ValueError(
                    f"{path}: expected an action reference such as press(power)"
                )
            inference = (
                module.run_pl_inference
                if task == "plan"
                else module.run_close_loop_inference
            )
            results = inference(model, processor, rows, output)
            module.test_totally_same(output)
        elif task == "bbox":
            results = module.run_bbox_inference(
                model,
                processor,
                rows,
                str(output),
                visualize_dir=str(args.result_dir / path.stem),
                gpu_id=gpu,
            )
        else:
            results = [
                module.run_keypage_inference(model, processor, row, gpu) for row in rows
            ]
            if not all(results):
                raise ValueError(f"Invalid key-page prediction in {path}")
            with output.open("x", encoding="utf-8") as f:
                for result in results:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
        if len(results) != len(rows):
            raise RuntimeError(
                f"{path}: got {len(results)} predictions for {len(rows)} samples"
            )


def main(task):
    parser = argparse.ArgumentParser(
        description=f"Evaluate {task} using one model per visible GPU."
    )
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--data_path", type=Path, required=True)
    parser.add_argument(
        "--root_path",
        type=Path,
        default=Path.cwd(),
        help="Root for relative image and mask paths",
    )
    parser.add_argument("--result_dir", type=Path, default=Path("results") / task)
    parser.add_argument("--node_rank", type=int, default=0)
    parser.add_argument("--total_nodes", type=int, default=1)
    parser.add_argument(
        "--multi_node",
        action="store_true",
        help="Defer aggregation until all nodes finish",
    )
    parser.add_argument("--inference_only", action="store_true")
    argv = sys.argv[1:]
    if task == "keypage" and argv and not argv[0].startswith("-"):
        if not 3 <= len(argv) <= 5:
            parser.error(
                "Expected model, data directory, image root and optional output directory and iteration"
            )
        argv = [
            arg
            for pair in zip(
                ("--model_name", "--data_path", "--root_path", "--result_dir"), argv
            )
            for arg in pair
        ]
    args = parser.parse_args(argv)
    if not 0 <= args.node_rank < args.total_nodes:
        parser.error("Invalid node rank or node count")
    files = input_files(args.data_path)[args.node_rank :: args.total_nodes]
    if not files:
        return
    args.result_dir.mkdir(parents=True, exist_ok=True)
    old = list(args.result_dir.glob("*_inference_*.jsonl"))
    if old and (
        args.total_nodes == 1
        or any(
            p.name.startswith(f"{task}_{f.stem}_inference_") for f in files for p in old
        )
    ):
        parser.error("Predictions already exist. Use a fresh result directory.")
    gpus = devices()[: len(files)]
    with ProcessPoolExecutor(
        max_workers=len(gpus), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(run_worker, task, args, gpu, files[i :: len(gpus)])
            for i, gpu in enumerate(gpus)
        ]
        for job in jobs:
            job.result()
    if not (args.inference_only or args.multi_node or args.total_nodes > 1):
        from aggregate_eval_results import aggregate

        aggregate(
            MODULES[task] + ".py",
            args.result_dir,
            str(args.data_path),
            args.model_name,
            str(args.root_path),
        )
