"""Avoid importing optional RL trainers on the supervised training path."""

from .sft_trainer import QwenSFTTrainer

__all__ = ["QwenSFTTrainer", "QwenDPOTrainer", "QwenGRPOTrainer"]


def __getattr__(name):
    if name == "QwenDPOTrainer":
        from .dpo_trainer import QwenDPOTrainer

        return QwenDPOTrainer
    if name == "QwenGRPOTrainer":
        from .grpo_trainer import QwenGRPOTrainer

        return QwenGRPOTrainer
    raise AttributeError(name)
