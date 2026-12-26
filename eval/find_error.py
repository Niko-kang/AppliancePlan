from actions import action_lines, normalize


def find_error_steps(gt_text, pred_text):
    """Use the same positional comparison as Task 2, including extra predictions."""
    refs = [normalize(line) for line in action_lines(gt_text)]
    preds = [normalize(line) for line in action_lines(pred_text)]
    return [
        i + 1
        for i in range(max(len(refs), len(preds)))
        if i >= len(refs) or i >= len(preds) or refs[i] != preds[i]
    ]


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
