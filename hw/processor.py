from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from hw.constants import IGNORE_INDEX, IMAGE_END_TOKEN, IMAGE_START_TOKEN, IMAGE_TOKEN
from hw.dataset import MathVQASample


@dataclass
class ProcessorConfig:
    image_size: int = 224
    num_tiles: int = 1
    tile_overlap: float = 0.0
    num_image_tokens: int = 49
    max_length: int = 512
    ignore_index: int = IGNORE_INDEX


class MathVLMProcessor:
    """Build model inputs from MathVQASample

    The processor owns all text/image preprocessing that must be deterministic
    across train and inference
    """

    def __init__(self, tokenizer: Any, config: ProcessorConfig | None = None) -> None:
        self.tokenizer = tokenizer
        self.config = config or ProcessorConfig()

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Convert image to tensor with shape [num_tiles, 3, image_size, image_size]

        Args:
            image: Source PIL image

        Returns:
            Normalized image tiles as a float tensor
        """
        image = image.convert("RGB")
        tiles = self._make_tiles(image)
        tensors = [self._image_to_tensor(tile) for tile in tiles]
        return torch.stack(tensors, dim=0)

    def build_prompt(self, sample: MathVQASample, include_answer: bool) -> str:
        """Build a text prompt with visual special tokens and options

        For training, include_answer=True should append the assistant answer
        For inference, include_answer=False should stop before the answer
        """
        image_tokens = " ".join([IMAGE_TOKEN] * self.config.num_image_tokens)
        options_text = "\n".join(sample.options)
        prompt = (
            f"{IMAGE_START_TOKEN} {image_tokens} {IMAGE_END_TOKEN}\n"
            "Question: "
            f"{sample.question}\n"
            "Options:\n"
            f"{options_text}\n"
            "Answer:"
        )
        if include_answer:
            prompt = f"{prompt} {sample.answer}"
        return prompt

    def tokenize_sample(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        """Return input_ids, attention_mask and labels for one sample

        labels must be IGNORE_INDEX for prompt tokens and real token ids only
        for the assistant answer
        """
        prompt = self.build_prompt(sample, include_answer=False)
        answer = f" {sample.answer}"
        prompt_ids = self._encode(prompt, add_special_tokens=False)
        answer_ids = self._encode(answer, add_special_tokens=False)
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_token_id is not None:
            answer_ids = answer_ids + [int(eos_token_id)]

        max_length = self.config.max_length
        if len(prompt_ids) + len(answer_ids) > max_length:
            keep_prompt = max(0, max_length - len(answer_ids))
            prompt_ids = prompt_ids[:keep_prompt]
        input_ids = (prompt_ids + answer_ids)[:max_length]
        labels = [self.config.ignore_index] * len(prompt_ids) + answer_ids
        labels = labels[: len(input_ids)]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __call__(self, sample: MathVQASample) -> dict[str, torch.Tensor]:
        item = self.tokenize_sample(sample)
        item["pixel_values"] = self.preprocess_image(sample.image)
        return item

    def collate(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Pad text fields and stack pixel_values

        Args:
            batch: Processed samples from this processor

        Returns:
            Padded text tensors and stacked image tensors
        """
        max_len = max(item["input_ids"].numel() for item in batch)
        pad_token_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)

        input_ids = []
        attention_mask = []
        labels = []
        for item in batch:
            pad_len = max_len - item["input_ids"].numel()
            input_ids.append(self._pad_1d(item["input_ids"], pad_len, pad_token_id))
            attention_mask.append(self._pad_1d(item["attention_mask"], pad_len, 0))
            labels.append(self._pad_1d(item["labels"], pad_len, self.config.ignore_index))

        return {
            "input_ids": torch.stack(input_ids, dim=0),
            "attention_mask": torch.stack(attention_mask, dim=0),
            "labels": torch.stack(labels, dim=0),
            "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        }

    def _make_tiles(self, image: Image.Image) -> list[Image.Image]:
        """Create padded square tiles from an image"""
        size = self.config.image_size
        num_tiles = max(1, self.config.num_tiles)
        if num_tiles == 1:
            return [ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC)]

        width, height = image.size
        crop_size = min(width, height)
        max_left = max(0, width - crop_size)
        step = max_left / max(1, num_tiles - 1)
        tiles = []
        for tile_idx in range(num_tiles):
            left = int(round(tile_idx * step))
            box = (left, 0, left + crop_size, height)
            tile = image.crop(box)
            tiles.append(ImageOps.pad(tile, (size, size), method=Image.Resampling.BICUBIC))
        return tiles

    def _image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        """Convert one RGB tile to normalized CHW tensor"""
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (tensor - mean) / std

    def _encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text with tokenizer compatibility fallbacks"""
        if hasattr(self.tokenizer, "encode"):
            return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))
        encoded = self.tokenizer(text, add_special_tokens=add_special_tokens)
        return list(encoded["input_ids"])

    @staticmethod
    def _pad_1d(tensor: torch.Tensor, pad_len: int, value: int) -> torch.Tensor:
        """Append padding to a one-dimensional tensor"""
        if pad_len <= 0:
            return tensor
        padding = torch.full((pad_len,), value, dtype=tensor.dtype, device=tensor.device)
        return torch.cat([tensor, padding], dim=0)
