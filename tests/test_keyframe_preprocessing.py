"""Keyframe preprocessing must remain usable without torch or torchvision.

The production checkpoint declares a Qwen2-VL image processor. Loading it through
``AutoProcessor`` also constructs Qwen's unused video processor, whose backend requires torch and
torchvision in recent transformers versions. This smoke test exercises the image-only request path
through the PIL / NumPy processor shipped by transformers.

    ./.venv/bin/python tests/test_keyframe_preprocessing.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimax_h3_mlx.config import TAG_TEXT, TAG_VIDEO
from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder


class FakeTokenizer:
    """The tiny tokenizer surface ``build_request`` needs."""

    SPECIAL = {"<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.SPECIAL[token]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        return {"input_ids": list(range(100, 100 + len(text.split())))}


class TinyModule(nn.Module):
    def __init__(self, shape: tuple[int, ...]):
        super().__init__()
        self.weight = mx.zeros(shape)


class TinyVision(TinyModule):
    def __init__(self):
        # MLX Conv3d layout: (out, depth, height, width, in).
        super().__init__((2, 2, 4, 4, 3))
        self.sanitize_called = False

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        self.sanitize_called = True
        return {key: value.transpose(0, 2, 3, 4, 1) for key, value in weights.items()}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "text_encoder").mkdir()
        processor_dir = root / "processor"
        processor_dir.mkdir()
        config = {
            "size": {"longest_edge": 16777216, "shortest_edge": 65536},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast",
        }
        (processor_dir / "preprocessor_config.json").write_text(json.dumps(config))

        encoder = MiniMaxH3TextEncoder.__new__(MiniMaxH3TextEncoder)
        encoder._model_dir = root / "text_encoder"
        encoder._image_processor = None
        encoder._tokenizer = FakeTokenizer()

        image = Image.new("RGB", (1600, 896), color=(32, 64, 96))
        input_ids, tags, vision_inputs = encoder.build_request("move forward", [image])
        pixel_values, grid_thw = vision_inputs

    assert grid_thw.tolist() == [[1, 56, 100]], grid_thw
    assert pixel_values.shape == (5600, 1536), pixel_values.shape
    assert pixel_values.dtype == np.float32
    assert input_ids.shape == (1, len(tags))
    # The label and prompt remain text; start/pads/end are video rows.
    assert tags.tolist().count(TAG_VIDEO) == 1402
    assert tags.tolist().count(TAG_TEXT) == 4

    # The release stores its vision Conv3d patch weight in torch's channels-first layout. Verify
    # the text-encoder loader delegates that conversion to mlx-vlm before updating the module.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        raw_vision = mx.arange(2 * 3 * 2 * 4 * 4).reshape(2, 3, 2, 4, 4)
        mx.save_safetensors(
            str(path / "model.safetensors"),
            {
                "model.language_model.weight": mx.ones((1,)),
                "model.visual.weight": raw_vision,
            },
        )
        encoder = MiniMaxH3TextEncoder.__new__(MiniMaxH3TextEncoder)
        encoder.num_layers = 1
        encoder.language = TinyModule((1,))
        encoder.vision = TinyVision()
        encoder._load_weights(path, mx.float32, verbose=False)

    assert encoder.vision.sanitize_called
    assert encoder.vision.weight.shape == (2, 2, 4, 4, 3)
    assert np.array_equal(np.array(encoder.vision.weight), np.array(raw_vision.transpose(0, 2, 3, 4, 1)))

    # Vision features occupy only the image-pad token slots, not the full language sequence.
    encoder.image_token_id = 11
    input_ids = mx.array([[7, 11, 11, 8]])
    text_embeds = mx.zeros((1, 4, 3))
    image_features = mx.array([[1, 2, 3], [4, 5, 6]])
    merged, image_mask = encoder._merge_image_features(input_ids, text_embeds, image_features)
    assert image_mask.tolist() == [[False, True, True, False]]
    assert merged.tolist() == [[[0, 0, 0], [1, 2, 3], [4, 5, 6], [0, 0, 0]]]
    print("keyframe preprocessing passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
