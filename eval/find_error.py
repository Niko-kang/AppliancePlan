import re
from difflib import SequenceMatcher


def find_error_steps(gt_text, pred_text):
    """Align predicted and reference steps and return the indices of mismatches."""

    def parse_steps(text):
        """Split an action sequence into individual instructions."""
        steps = [
            line.strip().lower() for line in text.strip().split("\n") if line.strip()
        ]
        return steps

    def extract_action_and_params(step):
        """Separate an action name from its arguments."""
        match = re.match(r"(\w+)\((.*)\)", step)
        if not match:
            return step, []
        action = match.group(1)
        params = [p.strip() for p in match.group(2).split(",")]
        return action, params

    def compare_plans(gt_text, pred_text):
        gt_steps = parse_steps(gt_text)
        pred_steps = parse_steps(pred_text)

        sm = SequenceMatcher(None, gt_steps, pred_steps)
        opcodes = sm.get_opcodes()

        errors = []

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                for k in range(i2 - i1):
                    gt_action, gt_params = extract_action_and_params(gt_steps[i1 + k])
                    pred_action, pred_params = extract_action_and_params(
                        pred_steps[j1 + k]
                    )
                    if gt_action == pred_action:
                        if gt_params != pred_params:
                            errors.append(
                                (
                                    i1 + k + 1,
                                    f"Argument mismatch: {gt_steps[i1 + k]} != {pred_steps[j1 + k]}",
                                )
                            )
                    else:
                        errors.append(
                            (
                                i1 + k + 1,
                                f"Action mismatch: {gt_steps[i1 + k]} != {pred_steps[j1 + k]}",
                            )
                        )

            elif tag == "replace":
                for k in range(i2 - i1):
                    errors.append(
                        (
                            i1 + k + 1,
                            f"Incorrect substitution: {gt_steps[i1 + k]} != {pred_steps[j1 + k] if j1+k < j2 else 'missing'}",
                        )
                    )
            elif tag == "delete":
                for k in range(i1, i2):
                    errors.append((k + 1, f"Missing step: {gt_steps[k]}"))
            elif tag == "insert":
                nearest = i1
                errors.append((nearest + 1, f"Extra steps: {pred_steps[j1:j2]}"))

        return errors

    errors = compare_plans(gt_text, pred_text)
    error_step_numbers = [error[0] for error in errors]
    return error_step_numbers


if __name__ == "__main__":
    gt = """open(fryer basket)
pick(food)
move(food, wooden table, fryer basket)
place(food, fryer basket)
close(fryer basket)
rotate(timer dial, 50min, clockwise 225°)
rotate(temperature dial, 200°C, clockwise 270°)
wait(50min)
open(fryer basket)
pick(food)
move(food, fryer basket, wooden table)
place(food, wooden table)"""

    pred = """open(fryer basket)
press(fryer basket)
pick(food)
move(food, wooden table, fryer basket)
place(food, fryer basket)
place(food, fryer basket)
close(fryer basket)
close(fryer basket)
rotate(timer dial, 50min, clockwise 226°)
rotate(temperature dial, 200°C, clockwise 270°)
open(fryer basket)
pick(food)

place(food, wooden table)
place(food, wooden table)"""

    error_numbers = find_error_steps(gt, pred)
    print("Incorrect step indices:", error_numbers)
