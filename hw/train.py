from __future__ import annotations

import argparse
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from hw.constants import IMAGE_TOKEN
from hw.dataset import MathVQADataset
from hw.model import MathVLM, ModelConfig
from hw.processor import MathVLMProcessor, ProcessorConfig


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML training config"""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible smoke runs"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_step(
    model: torch.nn.Module, batch: dict[str, torch.Tensor], optimizer: torch.optim.Optimizer
) -> float:
    """Run one optimization step and return scalar loss

    Args:
        model: Trainable torch module
        batch: Input batch accepted by the model
        optimizer: Optimizer for trainable parameters

    Returns:
        Detached scalar loss value
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(batch)
    loss = _extract_loss(output)
    if not torch.isfinite(loss):
        raise ValueError(f"Non-finite loss: {loss.item()}")
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu().item())


def run_training(config: dict[str, Any], fast_train: bool = False) -> None:
    """Main training entry point

    Args:
        config: Parsed training configuration
        fast_train: Limit the run to a tiny smoke step
    """
    data_cfg = config.get("data", {})
    trainer_cfg = config.get("trainer", {})
    processor_cfg = config.get("processor", {})

    device = torch.device(str(trainer_cfg.get("device", "cpu")))
    dataset = MathVQADataset(
        data_cfg["train_manifest"],
        split=str(data_cfg.get("split", "train")),
        max_samples=data_cfg.get("max_samples"),
    )
    tokenizer = SimpleTokenizer()
    processor = MathVLMProcessor(
        tokenizer,
        ProcessorConfig(
            image_size=int(processor_cfg.get("image_size", 224)),
            num_tiles=int(processor_cfg.get("num_tiles", 1)),
            tile_overlap=float(processor_cfg.get("tile_overlap", 0.0)),
            num_image_tokens=int(processor_cfg.get("num_image_tokens", 16)),
            max_length=int(processor_cfg.get("max_length", 256)),
            ignore_index=int(processor_cfg.get("ignore_index", -100)),
        ),
    )

    # Build the small vocabulary before creating the fixed-size toy LM
    for idx in range(len(dataset)):
        processor.tokenize_sample(dataset[idx])

    vision_hidden_size = 32
    text_hidden_size = 64
    model = MathVLM(
        vision_encoder=TinyVisionEncoder(vision_hidden_size),
        language_model=TinyCausalLM(vocab_size=4096, hidden_size=text_hidden_size),
        config=ModelConfig(
            vision_hidden_size=vision_hidden_size,
            text_hidden_size=text_hidden_size,
            num_image_tokens=processor.config.num_image_tokens,
            image_token_id=tokenizer.vocab[IMAGE_TOKEN],
        ),
    ).to(device)
    if config.get("model", {}).get("freeze_vision", True) or config.get("model", {}).get(
        "freeze_llm", True
    ):
        model.freeze_backbones()

    loader = DataLoader(
        dataset,
        batch_size=int(trainer_cfg.get("local_batch_size", 1)),
        shuffle=True,
        num_workers=int(trainer_cfg.get("num_workers", 0)),
        collate_fn=lambda samples: processor.collate([processor(sample) for sample in samples]),
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(trainer_cfg.get("learning_rate", 5e-4)),
        weight_decay=float(trainer_cfg.get("weight_decay", 0.0)),
    )

    max_steps = int(trainer_cfg.get("max_steps", 1))
    if fast_train:
        max_steps = min(max_steps, 1)
    grad_accum = max(
        1,
        int(trainer_cfg.get("global_batch_size", 1))
        // max(1, int(trainer_cfg.get("local_batch_size", 1))),
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    while step < max_steps:
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch)
            loss = _extract_loss(output) / grad_accum
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss: {loss.item()}")
            loss.backward()
            if (step + 1) % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if step >= max_steps:
                break

    if step % grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    save_path = trainer_cfg.get("save_checkpoint_path")
    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"adapter": model.adapter.state_dict(), "config": config}, path)


class SimpleTokenizer:
    """Whitespace tokenizer for local CPU smoke tests"""

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self.vocab = {"<pad>": 0, "<eos>": 1, IMAGE_TOKEN: 2}
        self.inverse_vocab = {0: "<pad>", 1: "<eos>", 2: IMAGE_TOKEN}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode whitespace tokens to stable integer ids"""
        ids = []
        for token in text.replace("\n", " ").split():
            if token not in self.vocab:
                idx = len(self.vocab)
                self.vocab[token] = idx
                self.inverse_vocab[idx] = token
            ids.append(self.vocab[token])
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        """Decode ids back to whitespace text"""
        if isinstance(ids, torch.Tensor):
            ids = ids.detach().cpu().tolist()
        tokens = []
        for idx in ids:
            token = self.inverse_vocab.get(int(idx), "")
            if skip_special_tokens and token in {"<pad>", "<eos>"}:
                continue
            tokens.append(token)
        return " ".join(tokens)

    def __call__(
        self, text: str, add_special_tokens: bool = False, **_: Any
    ) -> dict[str, list[int]]:
        """Tokenize text with a transformers-like return shape"""
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class TinyVisionEncoder(torch.nn.Module):
    """Tiny image encoder for CPU-only smoke training"""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(3, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> Any:
        """Encode images into a short patch sequence"""
        pooled = F.adaptive_avg_pool2d(pixel_values, (4, 4))
        patches = pooled.flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=self.proj(patches))


class TinyCausalLM(torch.nn.Module):
    """Small causal LM compatible with MathVLM forward calls"""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.rnn = torch.nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = torch.nn.Linear(hidden_size, vocab_size)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        """Return token embedding layer"""
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute token logits and optional causal loss"""
        hidden, _ = self.rnn(inputs_embeds)
        logits = self.head(hidden)
        loss = logits.sum() * 0.0
        if labels is not None and labels.shape[1] > 1:
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def generate(self, inputs_embeds: torch.Tensor, **_: Any) -> torch.Tensor:
        """Generate one greedy token from the final state"""
        hidden, _ = self.rnn(inputs_embeds)
        logits = self.head(hidden[:, -1:])
        return logits.argmax(dim=-1)


def _extract_loss(output: Any) -> torch.Tensor:
    """Extract loss tensor from common model output shapes"""
    if isinstance(output, dict):
        return output["loss"]
    if hasattr(output, "loss"):
        return output.loss
    if isinstance(output, torch.Tensor):
        return output
    raise TypeError("Model output does not contain a loss")


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move tensor batch values to a device"""
    return {key: value.to(device) for key, value in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fast-train", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(int(config.get("seed", 42)))
    run_training(config, fast_train=args.fast_train)


if __name__ == "__main__":
    main()
