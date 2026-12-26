"""Run tiny, randomly initialized vision-language models without downloading weights."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
    "Requires CPU PyTorch and Transformers 4.49.0",
)
class MultimodalForwardTest(unittest.TestCase):
    def test_independent_image_batches(self):
        import torch
        from transformers import (
            Qwen2_5_VLConfig,
            Qwen2_5_VLForConditionalGeneration,
            Qwen2VLConfig,
            Qwen2VLForConditionalGeneration,
        )

        from src.train import monkey_patch_forward as forwards

        for cfg, cls, prefix in (
            (Qwen2VLConfig, Qwen2VLForConditionalGeneration, "qwen_2"),
            (Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, "qwen2_5"),
        ):
            vision = dict(
                depth=1,
                num_heads=2,
                patch_size=14,
                temporal_patch_size=2,
                spatial_merge_size=2,
                hidden_size=32,
                intermediate_size=64,
            )
            if prefix == "qwen_2":
                vision["embed_dim"] = 32
            else:
                vision.update(
                    out_hidden_size=32, fullatt_block_indexes=[0], window_size=112
                )
            config = cfg(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                vision_config=vision,
                rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
                use_cache=False,
                image_token_id=60,
                video_token_id=61,
                vision_start_token_id=59,
                vision_end_token_id=62,
            )
            config._attn_implementation = "eager"
            model = cls(config)
            for fused in (False, True):
                with self.subTest(model=prefix, fused=fused):
                    forward = getattr(
                        forwards,
                        prefix
                        + "_mixed_modality_forward"
                        + ("_with_flce" if fused else ""),
                    )
                    model.rope_deltas = None
                    model.train(
                        not fused
                    )  # Exercise the fused variant's evaluation path on CPU.
                    with patch.object(
                        model, "get_rope_index", wraps=model.get_rope_index
                    ) as get_rope:
                        for width in (2, 4):
                            ids = torch.tensor(
                                [[1, 59] + [60] * (width // 2) + [62, 2]]
                            )
                            result = forward(
                                model,
                                input_ids=ids,
                                attention_mask=torch.ones_like(ids),
                                labels=ids,
                                pixel_values=torch.randn(width * 2, 1176),
                                image_grid_thw=torch.tensor([[1, 2, width]]),
                            )
                            self.assertTrue(torch.isfinite(result.loss))
                            if not fused:
                                result.loss.backward()
                                model.zero_grad()
                        self.assertEqual(get_rope.call_count, 2)

    def test_sft_training_and_validation_budget(self):
        import json
        import sys
        from types import SimpleNamespace

        import torch

        class Tokens:
            pad_token_id = 0

            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[1, 2, 3, 4]])}

        class Processor:
            tokenizer = Tokens()

            def __call__(self, **kwargs):
                return {
                    "input_ids": torch.tensor([[5, 6, 7]]),
                    "pixel_values": torch.ones(4, 2),
                    "image_grid_thw": torch.tensor([[1, 2, 2]]),
                }

        data = [
            {
                "image": "image.png",
                "conversations": [
                    {"from": "human", "value": "<image> test"},
                    {"from": "gpt", "value": "answer"},
                ],
            }
        ]
        args = SimpleNamespace(
            data_path=data,
            valid_path=data,
            image_folder="",
            fps=1,
            **{
                f"{k}_{attr}": None
                for k in ("image", "video")
                for attr in (
                    "min_pixels",
                    "max_pixels",
                    "resized_width",
                    "resized_height",
                )
            },
        )
        replacements = {
            "src.params": SimpleNamespace(DataArguments=object),
            "ujson": json,
            "qwen_vl_utils": SimpleNamespace(
                process_vision_info=lambda messages: ([object()], None)
            ),
        }
        with patch.dict(sys.modules, replacements):
            from src.dataset import make_supervised_data_module

            module = make_supervised_data_module(
                "qwen2_5_vl", Processor(), args, max_seq_length=9
            )
            for key in ("train_dataset", "eval_dataset"):
                row = module[key][0]
                self.assertEqual(row["input_ids"].numel(), 9)
                self.assertEqual(row["labels"].tolist(), [-100] * 7 + [1, 2])
                self.assertEqual(row["image_grid_thw"].tolist(), [[1, 2, 2]])
                module[key].max_seq_length = 7
                with self.assertRaisesRegex(ValueError, "no supervised tokens"):
                    module[key][0]
