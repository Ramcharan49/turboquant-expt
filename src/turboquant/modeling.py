from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    tokenizer: Any
    device: str


def _lazy_import_transformers() -> Tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformers runtime dependencies are missing. Install requirements.txt first."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer


def resolve_device(prefer_gpu: bool = False) -> str:
    torch, _, _ = _lazy_import_transformers()
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_model_load_kwargs(torch, dtype_name: str = "float16", low_cpu_mem_usage: bool = True) -> dict:
    if dtype_name == "auto":
        dtype = "auto"
    else:
        dtype = getattr(torch, dtype_name, torch.float16)
    return {
        "dtype": dtype,
        "low_cpu_mem_usage": low_cpu_mem_usage,
    }


def load_transformers_model(
    model_id: str,
    device: str = "cpu",
    torch_dtype: str = "float16",
    low_cpu_mem_usage: bool = True,
) -> LoadedModel:
    torch, AutoModelForCausalLM, AutoTokenizer = _lazy_import_transformers()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        **build_model_load_kwargs(
            torch,
            dtype_name=torch_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
        ),
    )
    model.to(device)
    model.eval()
    return LoadedModel(model=model, tokenizer=tokenizer, device=device)


def load_tokenizer(model_id: str):
    _, _, AutoTokenizer = _lazy_import_transformers()
    return AutoTokenizer.from_pretrained(model_id)
