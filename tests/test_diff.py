# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

import diff


class DiffTestModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(2))

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, inputs):
        return self.proj(inputs)


class DiffTestTokenizer:
    def encode(self, prompt, return_tensors):
        return torch.tensor([[1.0, 2.0]])


class TestDiff(unittest.TestCase):
    def test_register_forward_hook_captures_matching_layer_outputs(self):
        model = DiffTestModel()
        diff.layer_to_output = {}

        diff.register_forward_hook(model, layer_type=torch.nn.Linear)
        inputs = torch.tensor([[1.0, 2.0]])
        expected = model(inputs)

        self.assertEqual(list(diff.layer_to_output), ["proj"])
        torch.testing.assert_close(diff.layer_to_output["proj"], expected)

        diff.remove_all_hooks(model)
        self.assertEqual(len(model.proj._forward_hooks), 0)

    def test_main_writes_layer_difference_metrics_without_loading_a_model(self):
        model = DiffTestModel()
        tokenizer = DiffTestTokenizer()

        def fake_quantize_model(model, **kwargs):
            with torch.no_grad():
                model.proj.weight[0, 0] += 0.5
            return model

        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = Path(temp_dir)

            with (
                patch.object(
                    diff.AutoModelForCausalLM,
                    "from_pretrained",
                    return_value=model,
                ),
                patch.object(
                    diff.AutoTokenizer,
                    "from_pretrained",
                    return_value=tokenizer,
                ),
                patch.object(diff, "quantize_model", side_effect=fake_quantize_model),
            ):
                diff.main(
                    model_name="test-model",
                    model_args={},
                    device="cpu",
                    quant_args={},
                    quant_method=lambda: None,
                    prompt="test prompt",
                    log_dir=log_dir,
                )

            self.assertTrue((log_dir / "args.json").is_file())
            self.assertTrue((log_dir / "command_line.txt").is_file())
            self.assertTrue((log_dir / "diffs.csv").is_file())

            results = pd.read_csv(log_dir / "diffs.csv")
            self.assertEqual(results["layer"].tolist(), ["proj"])
            self.assertGreater(results.loc[0, "mean_square_error"], 0)
            self.assertLess(results.loc[0, "cosine_similarity"], 1)
            self.assertEqual(len(model.proj._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
