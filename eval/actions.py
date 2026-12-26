"""Offline plan scoring. See docs/EVALUATION.md for the pinned benchmark revision."""
import re


def normalize(text):
    return "".join(text.lower().replace("\uff0c", ",").split())


def action_lines(text):
    # Preserve malformed predictions at their original step instead of silently dropping them.
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]


def parse_plan(text):
    """Parse one complete atomic action per line, allowing nested part descriptions."""
    actions = []
    for line in action_lines(text):
        match = re.fullmatch(
            r"([a-zA-Z][a-zA-Z_0-9]*)\s*\((.*)\)", line.replace("\uff0c", ",")
        )
        if not match or re.search(r"\)\s*[,;]?\s*[a-zA-Z_]+\s*\(", match[2]):
            return []
        actions.append((match[1], [arg.strip() for arg in match[2].split(",")]))
    return actions


def compare_action_params(pred_action, gt_action):
    """Offline references require the action name and every supplied argument."""

    def render(action):
        name, args = action
        return normalize(f"{name}({','.join(args)})")

    return render(pred_action) == render(gt_action)


def score_plan(predicted, ground_truth):
    """Task 2 scores corresponding steps independently, then checks the full list."""
    expected = [normalize(line) for line in action_lines(ground_truth)]
    actual = [normalize(line) for line in action_lines(predicted)]
    matches = sum(a == b for a, b in zip(actual, expected))
    return {
        "exact_match": float(bool(expected) and expected == actual),
        "step_match": matches / len(expected) if expected else 0.0,
    }


def score_correction(predicted, ground_truth):
    """Compare the next predicted action with a single annotated corrective step."""
    refs = parse_plan(ground_truth)
    if len(refs) != 1:
        raise ValueError("Expected exactly one corrective action as reference")
    first = next(iter(action_lines(predicted)), "")
    actions = parse_plan(first)
    correct = float(bool(actions) and compare_action_params(actions[0], refs[0]))
    return {"exact_match": correct, "step_match": correct}
