"""Dispatch from checkpoint metadata even if a local checkpoint was renamed."""


def qwen_model_type(model_id):
    from transformers import AutoConfig

    model_type = AutoConfig.from_pretrained(model_id).model_type
    if model_type not in ("qwen2_vl", "qwen2_5_vl"):
        raise ValueError(f"Unsupported vision-language model type: {model_type}")
    return model_type
