from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vision_hidden_size: int
    text_hidden_size: int
    num_image_tokens: int
    image_token_id: int


class VisionToTextAdapter(nn.Module):
    """Map vision encoder hidden states to LLM embedding space"""

    def __init__(
        self,
        vision_hidden_size: int,
        text_hidden_size: int,
        num_image_tokens: int,
    ) -> None:
        super().__init__()
        self.vision_hidden_size = vision_hidden_size
        self.text_hidden_size = text_hidden_size
        self.num_image_tokens = num_image_tokens

        hidden_size = max(text_hidden_size, vision_hidden_size)
        self.proj = nn.Sequential(
            nn.LayerNorm(vision_hidden_size),
            nn.Linear(vision_hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, text_hidden_size),
        )

    def forward(self, vision_hidden_states: torch.Tensor) -> torch.Tensor:
        """Return visual embeddings [B, num_image_tokens, text_hidden_size]"""
        if vision_hidden_states.ndim != 3:
            raise ValueError("vision_hidden_states must have shape [B, N, H]")

        states = vision_hidden_states
        if states.shape[1] != self.num_image_tokens:
            states = states.transpose(1, 2)
            states = F.interpolate(
                states, size=self.num_image_tokens, mode="linear", align_corners=False
            )
            states = states.transpose(1, 2)
        return self.proj(states)


def merge_visual_embeddings(
    input_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    visual_embeds: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Replace embeddings at <image> token positions with visual embeddings

    Args:
        input_embeds: [B, L, D] text embeddings
        input_ids: [B, L] token ids
        visual_embeds: [B, K, D] visual embeddings
        image_token_id: token id used as visual placeholder

    Returns:
        Tensor [B, L, D] with visual embeddings inserted

    Assumption for public tests:
        each row has exactly K positions where input_ids == image_token_id
    """
    merged = input_embeds.clone()
    for row_idx in range(input_ids.shape[0]):
        positions = torch.nonzero(input_ids[row_idx] == image_token_id, as_tuple=False).flatten()
        if positions.numel() != visual_embeds.shape[1]:
            raise ValueError(
                "Number of image token positions must match visual embeddings "
                f"({positions.numel()} != {visual_embeds.shape[1]})"
            )
        merged[row_idx, positions] = visual_embeds[row_idx].to(
            dtype=merged.dtype, device=merged.device
        )
    return merged


class MathVLM(nn.Module):
    """Thin wrapper around vision encoder, adapter and language model

    In Track A/B, vision encoder and LLM should be frozen; adapter trainable
    """

    def __init__(
        self, vision_encoder: nn.Module, language_model: nn.Module, config: ModelConfig
    ) -> None:
        super().__init__()
        self.vision_encoder = vision_encoder
        self.language_model = language_model
        self.config = config
        self.adapter = VisionToTextAdapter(
            vision_hidden_size=config.vision_hidden_size,
            text_hidden_size=config.text_hidden_size,
            num_image_tokens=config.num_image_tokens,
        )

    def freeze_backbones(self) -> None:
        """Freeze vision encoder and language model parameters"""
        for p in self.vision_encoder.parameters():
            p.requires_grad = False
        for p in self.language_model.parameters():
            p.requires_grad = False

    def forward(self, batch: dict[str, torch.Tensor]) -> Any:
        """Forward pass with loss

        Args:
            batch: Batch with input_ids, attention_mask, labels and pixel_values

        Returns:
            Language model output with a loss field
        """
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels")
        vision_hidden_states = self._encode_images(batch["pixel_values"])
        visual_embeds = self.adapter(vision_hidden_states)

        embedding_layer = self.language_model.get_input_embeddings()
        input_embeds = embedding_layer(input_ids)
        inputs_embeds = merge_visual_embeddings(
            input_embeds=input_embeds,
            input_ids=input_ids,
            visual_embeds=visual_embeds,
            image_token_id=self.config.image_token_id,
        )
        return self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

    @torch.no_grad()
    def generate(self, batch: dict[str, torch.Tensor], **generation_kwargs: Any) -> torch.Tensor:
        """Generate answer token ids"""
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        vision_hidden_states = self._encode_images(batch["pixel_values"])
        visual_embeds = self.adapter(vision_hidden_states)
        input_embeds = self.language_model.get_input_embeddings()(input_ids)
        inputs_embeds = merge_visual_embeddings(
            input_embeds=input_embeds,
            input_ids=input_ids,
            visual_embeds=visual_embeds,
            image_token_id=self.config.image_token_id,
        )
        if hasattr(self.language_model, "generate"):
            return self.language_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
        outputs = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
        return logits[:, -1:].argmax(dim=-1)

    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode image tiles and return [B, N, H] hidden states"""
        batch_size = pixel_values.shape[0]
        if pixel_values.ndim == 5:
            tiles = pixel_values.shape[1]
            flat_pixels = pixel_values.flatten(0, 1)
        else:
            tiles = 1
            flat_pixels = pixel_values

        try:
            vision_output = self.vision_encoder(pixel_values=flat_pixels)
        except TypeError:
            vision_output = self.vision_encoder(flat_pixels)
        hidden = _extract_hidden_states(vision_output)
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        if tiles > 1:
            hidden = hidden.reshape(batch_size, tiles * hidden.shape[1], hidden.shape[2])
        return hidden


def _extract_hidden_states(output: Any) -> torch.Tensor:
    """Extract hidden states from common model output shapes"""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        if "last_hidden_state" in output:
            return output["last_hidden_state"]
        if "hidden_states" in output:
            return output["hidden_states"]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError("Could not extract vision hidden states")
