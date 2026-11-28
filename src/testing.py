"""Test doubles: a tiny random instance of the real Apertus 1.5 architecture and a tokenizer with its special tokens.

Used by ``tests/`` and by ``--model-id tiny-random`` (CPU smoke runs of train/predict that need no weights download).
Nothing here is used by a real run.
"""

from __future__ import annotations

import re

import torch

TINY_MODEL_ID = "tiny-random"
DUMMY_AUX_ID = "dummy-aux"  # a tiny random DINOv2-with-registers for --aux-encoder in CPU tests and smoke runs
IMAGE_TOKEN_ID, IMAGE_TOKEN_OFFSET, CODEBOOK = 250, 300, 32


class FakeTokenizer:
    """Byte-level tokenizer with the Apertus 1.5 special tokens (ids inside the tiny text vocabulary)."""

    special = {
        "<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3,
        "<|img_start|>": 201, "<|img_token_start|>": 202, "<|img_end_of_row|>": 203, "<|img_end|>": 204,
        "<|system_start|>": 205, "<|system_end|>": 206, "<|developer_start|>": 207, "<|developer_end|>": 208,
        "<|user_start|>": 209, "<|user_end|>": 210, "<|assistant_start|>": 211, "<|image|>": IMAGE_TOKEN_ID,
    }
    pad_token_id, eos_token_id, unk_token_id = 3, 2, 0

    def __init__(self):
        tokens = sorted(self.special, key=len, reverse=True)
        self.pattern = re.compile("(" + "|".join(re.escape(token) for token in tokens) + ")")

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in self.pattern.split(text):
            if piece in self.special:
                ids.append(self.special[piece])
            elif piece:
                ids.extend(5 + (byte % 190) for byte in piece.encode("utf-8"))
        return ids

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, str):
            return {"input_ids": self.encode(text)}
        return {"input_ids": [self.encode(item) for item in text]}

    def convert_tokens_to_ids(self, token):
        return self.special.get(token, self.unk_token_id)


class FakeProcessor:
    """Renders the Apertus 1.5 chat template for a system message and one user turn (thinking off)."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        system = messages[0]["content"] if messages[0]["role"] == "system" else "You are Apertus 1.5 Omni."
        user = next(message for message in messages if message["role"] == "user")["content"]
        parts = user if isinstance(user, list) else [{"type": "text", "text": user}]
        body = "".join("<|image|>" if part["type"] == "image" else part["text"] for part in parts)
        deliberation = "enabled" if enable_thinking else "disabled"
        text = (
            f"<s><|system_start|>{system}<|system_end|><|developer_start|>Deliberation: {deliberation}\n"
            f"Tool Capabilities: disabled<|developer_end|><|user_start|>{body}<|user_end|>"
        )
        return text + ("<|assistant_start|>" if add_generation_prompt else "")


def tiny_config():
    from transformers import Apertus1p5Config

    return Apertus1p5Config(
        text_config=dict(
            vocab_size=352, output_vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=16384, pad_token_id=3,
        ),
        vision_tokenizer_config=dict(
            codebook_size=CODEBOOK, embed_dim=8, latent_channels=8, base_channels=32, channel_multiplier=(1, 1, 1, 1, 1), num_res_blocks=1,
        ),
        audio_tokenizer_config=dict(
            model_type="wavtokenizer", hidden_size=16, codebook_size=8, codebook_dim=16, decoder_hidden_size=16,
            decoder_intermediate_size=32, decoder_num_layers=1, num_filters=4, decoder_attention_num_groups=4, num_lstm_layers=1,
        ),
        image_token_id=IMAGE_TOKEN_ID, audio_token_id=251, image_token_offset=IMAGE_TOKEN_OFFSET, audio_token_offset=IMAGE_TOKEN_OFFSET + CODEBOOK,
    )


def tiny_model(seed: int = 0):
    from transformers import Apertus1p5ForConditionalGeneration

    torch.manual_seed(seed)
    return Apertus1p5ForConditionalGeneration(tiny_config()).eval()


def tiny_aux_model(num_register_tokens: int = 4, image_size: int = 32, patch_size: int = 8, seed: int = 0):
    """A tiny random DINOv2 (with ``num_register_tokens`` registers; 0 = plain DINOv2) for aux-encoder tests."""
    from transformers import Dinov2Config, Dinov2Model, Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    torch.manual_seed(seed)
    common = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, image_size=image_size, patch_size=patch_size)
    if num_register_tokens:
        return Dinov2WithRegistersModel(Dinov2WithRegistersConfig(num_register_tokens=num_register_tokens, **common)).eval()
    return Dinov2Model(Dinov2Config(**common)).eval()
