from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np


@dataclass(frozen=True)
class KVCacheSample:
    layer_index: int
    kv_kind: str
    tensor: np.ndarray
    dtype: str
    shape: Sequence[int]
    seq_len: int
    head_dim: int
    num_heads: int


def flatten_kv_tensor(tensor: np.ndarray) -> np.ndarray:
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError("Expected KV tensor shape [batch, heads, seq, head_dim]")
    return arr.reshape(-1, arr.shape[-1])


def normalize_past_key_values(past_key_values: Iterable) -> List[KVCacheSample]:
    samples: List[KVCacheSample] = []
    for layer_index, layer in enumerate(past_key_values):
        key, value = layer[:2]
        for kv_kind, tensor in (("k", key), ("v", value)):
            arr = tensor.detach().cpu().numpy()
            samples.append(
                KVCacheSample(
                    layer_index=layer_index,
                    kv_kind=kv_kind,
                    tensor=arr,
                    dtype=str(tensor.dtype).replace("torch.", ""),
                    shape=arr.shape,
                    seq_len=arr.shape[-2],
                    head_dim=arr.shape[-1],
                    num_heads=arr.shape[1],
                )
            )
    return samples


def extract_kv_samples(model, tokenizer, prompt: str, device: str) -> List[KVCacheSample]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for KV extraction") from exc

    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded, use_cache=True, return_dict=True)

    if outputs.past_key_values is None:
        raise RuntimeError("Model did not return past_key_values")
    return normalize_past_key_values(outputs.past_key_values)
