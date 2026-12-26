"""Summarize observed outcomes from a simulator or robot. Never infer success from text."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(episodes):
    completed = []
    successes = 0
    corrected = 0
    attempts = 0
    seen = set()
    for row in episodes:
        key = row["id"]
        if not key or key in seen:
            raise ValueError(f"Missing or repeated episode id: {key}")
        seen.add(key)
        done, total = row["completed_steps"], row["total_steps"]
        if (
            type(total) is not int
            or type(done) is not int
            or total <= 0
            or not 0 <= done <= total
        ):
            raise ValueError(f"Invalid step counts in {key}")
        success = row["success"]
        if type(success) is not bool or (success and done != total):
            raise ValueError(f"Inconsistent success flag in {key}")
        feedback = row.get("correction_success", [])
        if not isinstance(feedback, list) or any(type(x) is not bool for x in feedback):
            raise ValueError(f"Expected observed correction outcomes in {key}")
        completed.append(done / total)
        successes += success
        corrected += sum(feedback)
        attempts += len(feedback)
    if not completed:
        raise ValueError("Empty execution log")
    return {
        "episodes": len(completed),
        "task_completion_rate": mean(completed),
        "task_success_rate": successes / len(completed),
        "correction_steps": attempts,
        "step_wise_success_rate": corrected / attempts if attempts else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8") as source:
        print(
            json.dumps(
                summarize(json.loads(line) for line in source if line.strip()), indent=2
            )
        )
