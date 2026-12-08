"""CLIP ViT-B/32 (OpenAI weights) image/text embeddings.

The same OpenAI weights are what transformers.js serves as Xenova/clip-vit-base-patch32,
so text queries typed in the web viewer land in the same space as these image vectors.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

MODEL, PRETRAINED = "ViT-B-32-quickgelu", "openai"


@lru_cache(maxsize=1)
def load(device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(MODEL), device


@torch.no_grad()
def embed_images(paths: list[Path], batch: int = 64) -> np.ndarray:
    model, preprocess, _, device = load()
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]]).to(device)
        f = model.encode_image(x)
        out.append(torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_texts(texts: list[str]) -> np.ndarray:
    model, _, tok, device = load()
    f = model.encode_text(tok(texts).to(device))
    return torch.nn.functional.normalize(f, dim=-1).float().cpu().numpy()


def loop_candidates(emb: np.ndarray, min_gap: int = 30, k: int = 3, min_sim: float = 0.9) -> list[tuple[int, int]]:
    """Keyframe pairs that look alike but are far apart in time: candidate loop closures."""
    sim = emb @ emb.T
    pairs = set()
    for i in range(len(emb)):
        s = sim[i].copy()
        lo, hi = max(0, i - min_gap), min(len(emb), i + min_gap + 1)
        s[lo:hi] = -1
        for j in np.argsort(-s)[:k]:
            if s[j] >= min_sim:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)
