"""Checkpoint loading & Safetensors serialization helpers for MagiNet."""

import json
import math
import os
from typing import Any

import torch


def _device_to_safetensors_str(map_location: Any) -> str:
    if map_location is None:
        return "cpu"
    if isinstance(map_location, torch.device):
        if map_location.type == "cuda":
            return f"cuda:{map_location.index or 0}"
        return "cpu"
    s = str(map_location)
    if s == "cuda":
        return "cuda:0"
    return s


def save_model_safetensors(
    path: str,
    state_dict: dict[str, torch.Tensor],
    metadata: dict[str, Any] | None = None,
) -> str:
    """Save a model state_dict and JSON metadata to a `.safetensors` file."""
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tensors = {
        k: v.detach().cpu().contiguous().clone()
        for k, v in state_dict.items()
    }
    meta_str: dict[str, str] = {"format": "magi-safetensors-v1"}
    if metadata:
        for k, v in metadata.items():
            if v is None:
                continue
            if isinstance(v, float) and not math.isfinite(v):
                continue
            meta_str[str(k)] = json.dumps(v)
    save_file(tensors, path, metadata=meta_str)
    return path


def load_checkpoint_data(path: str, map_location: Any = "cpu") -> dict[str, Any]:
    """Load either a `.safetensors` or legacy `.pt` Magi checkpoint seamlessly."""
    if str(path).lower().endswith(".safetensors"):
        from safetensors import safe_open

        dev = _device_to_safetensors_str(map_location)
        model_state: dict[str, torch.Tensor] = {}
        payload: dict[str, Any] = {}
        with safe_open(path, framework="pt", device=dev) as f:
            raw_meta = f.metadata() or {}
            for k in f.keys():
                model_state[k] = f.get_tensor(k)
        for k, v in raw_meta.items():
            if k == "format":
                continue
            try:
                payload[k] = json.loads(v)
            except Exception:
                payload[k] = v
        if any(k.startswith("backbone.") for k in model_state):
            payload["model_state"] = {
                k[len("backbone.") :]: v
                for k, v in model_state.items()
                if k.startswith("backbone.")
            }
            if any(k.startswith("adapter.") for k in model_state):
                payload["adapter_state"] = {
                    k[len("adapter.") :]: v
                    for k, v in model_state.items()
                    if k.startswith("adapter.")
                }
        else:
            payload["model_state"] = model_state
        return payload

    return torch.load(path, map_location=map_location, weights_only=False)
