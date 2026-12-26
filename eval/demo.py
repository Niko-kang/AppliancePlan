"""Generate an initial plan and optionally request corrections from new observations."""
import argparse
from pathlib import Path

from actions import action_lines
from runtime import process_images

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/images/espresso.jpg"
DEFAULT_TASK = (
    "The cup and beans are in place. Plan how to brew one espresso. Use the control "
    "panel reference on the right and the appliance on the left. Return one action "
    "per line using press(part, target_state, count) or wait(duration)."
)


def generate(model, processor, question, paths, max_tokens):
    from vllm import SamplingParams

    images, _ = process_images(paths)
    parts = [{"type": "image", "image": image} for image in images]
    parts.append({"type": "text", "text": question})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True
    )
    outputs = model.generate(
        [{"prompt": prompt, "multi_modal_data": {"image": images}}],
        sampling_params=SamplingParams(temperature=0.1, max_tokens=max_tokens),
    )
    return outputs[0].outputs[0].text.strip()


def interact(predict, task, manuals, observation, read=input):
    """A human supplies the executed history and each new image. No actuators are connected."""
    plan = predict(task, [*manuals, observation])
    print("Initial plan", plan, sep="\n")
    history = []
    while True:
        executed = read("Executed action (empty to stop)> ").strip()
        if not executed:
            return
        history.append(executed)
        current = Path(read("New observation path> ").strip()).expanduser()
        prompt = (
            f"{task}\nInitial plan:\n{plan}\nExecuted actions:\n"
            + "\n".join(history)
            + "\nUse the current observation to predict only the next corrective action."
        )
        answer = predict(prompt, [*manuals, current])
        print(
            "Next action",
            next(iter(action_lines(answer)), "[empty response]"),
            sep="\n",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_name", required=True, help="Local checkpoint directory or Hub ID"
    )
    parser.add_argument("--image", type=Path, default=EXAMPLE)
    parser.add_argument(
        "--manual",
        type=Path,
        action="append",
        default=[],
        help="Repeat for each manual page",
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()
    for p in [*args.manual, args.image]:
        if not p.is_file():
            parser.error(f"Missing image: {p}")
    from transformers import AutoProcessor
    from vllm import LLM

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = LLM(
        model=args.model_name, limit_mm_per_prompt={"image": len(args.manual) + 1}
    )

    def predict(prompt, paths):
        return generate(model, processor, prompt, paths, 512)

    if args.interactive:
        interact(predict, args.task, args.manual, args.image)
    else:
        print(predict(args.task, [*args.manual, args.image]))


if __name__ == "__main__":
    main()
