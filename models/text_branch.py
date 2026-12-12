import gc
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from extract_text import clip
from extract_text.text_encoder import Text_encoder


class TextProjector(nn.Module):
    def __init__(self, text_dim, embedding_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, text_embedding):
        return F.normalize(self.net(text_embedding.float()), dim=-1)


def load_class_prompts(attribute_path, class_names, only_name=False):
    with open(attribute_path, "r", encoding="utf-8") as handle:
        attributes = json.load(handle)
    prompts = []
    for class_name in class_names:
        if only_name:
            prompts.append(class_name)
            continue
        if class_name not in attributes:
            raise KeyError(f"Missing class '{class_name}' in attribute file: {attribute_path}")
        current = attributes[class_name]
        if isinstance(current, dict) and "text prompt" in current:
            prompts.append(current["text prompt"])
        else:
            attr_string = ", ".join(f"'{k}':'{v}'" for k, v in current.items())
            prompts.append(f"A hyperspectral image of '{class_name}, {attr_string}.")
    return prompts


def _build_text_encoder_from_clip(pretrain_loc, device):
    pretrained = torch.jit.load(pretrain_loc, map_location="cpu").state_dict()
    embed_dim = pretrained["text_projection"].shape[1]
    context_length = pretrained["positional_embedding"].shape[0]
    vocab_size = pretrained["token_embedding.weight"].shape[0]
    transformer_width = pretrained["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = 12

    text_encoder = Text_encoder(
        embed_dim=embed_dim,
        context_length=context_length,
        vocab_size=vocab_size,
        transformer_width=transformer_width,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
    )
    model_state = text_encoder.state_dict()
    filtered = {
        key: value
        for key, value in pretrained.items()
        if key in model_state and "visual" not in key.split(".")
    }
    for key in ["input_resolution", "context_length", "vocab_size"]:
        filtered.pop(key, None)
    model_state.update(filtered)
    text_encoder.load_state_dict(model_state)
    text_encoder.to(device)
    text_encoder.eval()
    for param in text_encoder.parameters():
        param.requires_grad_(False)
    return text_encoder, embed_dim


@torch.no_grad()
def build_frozen_text_embeddings(text_cfg, class_names, device):
    prompts = load_class_prompts(
        text_cfg["attribute_path"],
        class_names,
        only_name=bool(text_cfg.get("only_name", False)),
    )
    encode_device = torch.device(text_cfg.get("encode_device", "cpu"))
    tokens = torch.cat([clip.tokenize(prompt, truncate=True) for prompt in prompts], dim=0).to(encode_device)
    text_encoder, text_dim = _build_text_encoder_from_clip(text_cfg["pretrain_loc"], encode_device)
    embeddings = text_encoder(tokens).detach().to(device)
    del text_encoder, tokens
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings, text_dim, prompts
