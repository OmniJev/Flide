"""A chat model's pictures carry every tensor its processor returns for the vision tower, without a GPU: LFM2-VL's
processor gives spatial_shapes and pixel_attention_mask beside pixel_values (the tiles of each picture), and the
chat-model reading kept only Qwen's and Gemma 4's keys, so a picture to an LFM2-VL chat model raised KeyError in its
vision tower. The keys a processor does not return stay absent.

    python tests/test_next_token_vision_keys.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flide.formats.next_token import NextToken  # noqa: E402

SUFFIX = [7, 8]


class Lfm2VlImageProcessor:
    pass


class Gemma4ImageProcessor:
    pass


class Processor:
    def __init__(self, ip, out):
        self.image_processor, self.out = ip, out

    def __call__(self, text, images, return_tensors):
        return {"input_ids": torch.tensor([[1, 2, 3, 4, *SUFFIX]]), **self.out}


def vision(ip, out):
    fmt = object.__new__(NextToken)
    fmt._processor = Processor(ip, out)
    return fmt._vision([1, 2], [None], "text", SUFFIX)


def main():
    px, shapes, mask = torch.zeros(2, 1024, 768), torch.tensor([[32, 32], [16, 24]]), torch.ones(2, 1024, dtype=torch.int32)
    ids, v = vision(Lfm2VlImageProcessor(), {"pixel_values": px, "spatial_shapes": shapes, "pixel_attention_mask": mask})
    assert ids == [1, 2, 3, 4], ids
    assert sorted(v) == ["pixel_attention_mask", "pixel_values", "spatial_shapes"], sorted(v)
    assert v["spatial_shapes"] is shapes and v["pixel_attention_mask"] is mask and v["pixel_values"] is px
    pos, tt = torch.zeros(1, 280, 2), torch.zeros(1, 7, dtype=torch.long)
    ids, v = vision(Gemma4ImageProcessor(), {"pixel_values": px, "image_position_ids": pos, "mm_token_type_ids": tt})
    assert sorted(v) == ["image_position_ids", "mm_token_type_ids", "pixel_values"], sorted(v)
    assert v["mm_token_type_ids"].shape == (1, 4)
    print("ok: LFM2-VL's spatial_shapes and pixel_attention_mask reach the vision tower; Gemma 4's keys as before")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
