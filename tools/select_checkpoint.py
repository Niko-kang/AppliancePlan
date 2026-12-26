"""Select an existing epoch checkpoint using its numeric step or validation loss."""

import argparse
import json
import math
from pathlib import Path


def select(directory, strategy):
    paths = {
        int(p.name.split("-")[1]): p
        for p in directory.glob("checkpoint-*")
        if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
    }
    if not paths:
        raise ValueError(f"No checkpoints under {directory}")
    latest = paths[max(paths)]
    if strategy == "latest":
        return latest
    state = json.loads((latest / "trainer_state.json").read_text())
    metrics = [
        (row["eval_loss"], row["step"])
        for row in state["log_history"]
        if row.get("step") in paths
        and "eval_loss" in row
        and math.isfinite(row["eval_loss"])
    ]
    if not metrics:
        raise ValueError("No saved checkpoint has a finite validation loss")
    return paths[min(metrics)[1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("strategy", choices=["latest", "best_eval_loss"])
    args = parser.parse_args()
    print(select(args.directory, args.strategy))
