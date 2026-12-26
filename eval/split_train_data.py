#!/usr/bin/env python3
"""Create a reproducible held-out split from a JSON array."""
import argparse
import json
import os
import random


def split_data(input_file, train_output, test_output, test_ratio=0.05, seed=42):
    """Shuffle with a fixed seed and write disjoint subsets."""

    if not 0 < test_ratio < 1:
        raise ValueError("The held-out fraction must be strictly between 0 and 1")
    if len({os.path.realpath(p) for p in (input_file, train_output, test_output)}) != 3:
        raise ValueError("Input and output paths must be distinct")

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Missing input: {input_file}")

    print(f"Reading {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array, got {type(data)}")

    total_samples = len(data)
    print(f"Samples: {total_samples}")

    shuffled_data = data.copy()
    if total_samples < 2:
        raise ValueError("Need at least two samples to create disjoint splits")
    random.Random(seed).shuffle(shuffled_data)

    test_size = int(total_samples * test_ratio)
    if test_size == 0:
        test_size = 1
        print("Using one held-out sample for this small split")

    train_size = total_samples - test_size
    print(f"Training samples: {train_size} ({train_size/total_samples*100:.2f}%)")
    print(f"Held-out samples: {test_size} ({test_size/total_samples*100:.2f}%)")

    test_data = shuffled_data[:test_size]
    train_data = shuffled_data[test_size:]

    os.makedirs(
        os.path.dirname(train_output) if os.path.dirname(train_output) else ".",
        exist_ok=True,
    )
    os.makedirs(
        os.path.dirname(test_output) if os.path.dirname(test_output) else ".",
        exist_ok=True,
    )

    print(f"Writing training data to {train_output}")
    with open(train_output, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    print(f"Writing held-out data to {test_output}")
    with open(test_output, "w", encoding="utf-8") as f:
        json.dump(test_data, f, ensure_ascii=False, indent=2)

    print("Split complete")
    print(f"  Training: {train_output} ({len(train_data)} samples)")
    print(f"  Held out: {test_output} ({len(test_data)} samples)")


def main():
    parser = argparse.ArgumentParser(
        description="Split a JSON array into training and held-out samples"
    )
    parser.add_argument("--input_file", type=str, required=True, help="Input JSON file")
    parser.add_argument(
        "--train_output", type=str, required=True, help="Output training JSON"
    )
    parser.add_argument(
        "--test_output", type=str, required=True, help="Output held-out JSON"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.05,
        help="Held-out fraction (default 0.05)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42)")

    args = parser.parse_args()

    try:
        split_data(
            args.input_file,
            args.train_output,
            args.test_output,
            args.test_ratio,
            args.seed,
        )
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
