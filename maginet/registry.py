"""Allowlisted Hugging Face model registry with mandatory SHA-256 verification.

Security invariants:
  - Only downloads from the pinned repository `Pratik-3706/Magi`.
  - Only downloads explicit allowlisted filenames (no arbitrary URLs or path traversal).
  - Never downloads multiple models eagerly; each preset fetches only its own single artifact.
  - Every downloaded artifact is verified against its pinned SHA-256 digest before loading.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Final

HF_REPO_ID: Final[str] = "Pratik-3706/Magi"
_HASH_CHUNK_BYTES: Final[int] = 1 << 20  # 1 MiB streaming buffer


class IntegrityError(RuntimeError):
    """Raised when a downloaded or cached model fails SHA-256 verification."""


@dataclass(frozen=True)
class ModelSpec:
    """Immutable metadata for a verified MagiNet model artifact."""

    name: str
    filename: str
    backend: str          # "torch" (.safetensors) or "onnx" (.onnx)
    size_bytes: int
    sha256: str
    params: str
    description: str


MODEL_REGISTRY: Final[dict[str, ModelSpec]] = {
    "v3.6": ModelSpec(
        name="v3.6",
        filename="checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors",
        backend="torch",
        size_bytes=264_518_524,
        sha256="179cc517c99d487ecdddf8767642b1a72a4dad4558d762ce311182144d513fbd",
        params="66.1M",
        description="Flagship Magi v3.6 (Melchior + Balthasar + Casper 125K adapter): 98.9% 1v OPEN / 100.0% 8x3",
    ),
    "flash": ModelSpec(
        name="flash",
        filename="onnx/magi_v36_open_int8.onnx",
        backend="onnx",
        size_bytes=62_160_403,
        sha256="baffe764e515213b79dfcd540623c27df8a69d4c503f83a576184009685ed87a",
        params="66.1M (INT8)",
        description="Compact 62.2 MB INT8 ONNX single-view 1v OPEN build for fast CPU inference",
    ),
    "v3.5": ModelSpec(
        name="v3.5",
        filename="checkpoints/colab_ckpts/v3.5/magi_v35_best.safetensors",
        backend="torch",
        size_bytes=264_015_628,
        sha256="15ba12ca21676f6ca1afbdfbe2d41f1c76f41e591036b91a05c9dc1919197a2c",
        params="66.0M",
        description="Magi v3.5 distilled backbone (pre-Casper)",
    ),
    "v2.5": ModelSpec(
        name="v2.5",
        filename="checkpoints/colab_ckpts/v25/magi_v25_best.safetensors",
        backend="torch",
        size_bytes=264_015_548,
        sha256="aeda59282906e915d515c0cfdc51f8aa392564729565087901f9a4220d2800ed",
        params="66.0M",
        description="Magi v2.5 highway/trap post-trained checkpoint",
    ),
}

# Friendly aliases mapping preset names -> canonical registry model key
MODEL_ALIASES: Final[dict[str, str]] = {
    "default": "v3.6",
    "magi": "v3.6",
    "v36": "v3.6",
    "open": "v3.6",
    "full": "v3.6",
    "int8": "flash",
    "onnx": "flash",
    "v35": "v3.5",
    "v25": "v2.5",
}


def resolve_model_spec(model_name: str) -> ModelSpec:
    """Resolve a model name or alias strictly against the allowlist."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name must be a non-empty string.")
    key = model_name.strip().lower()
    key = MODEL_ALIASES.get(key, key)
    if key not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model {model_name!r}. Valid models: {valid}")
    return MODEL_REGISTRY[key]


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Compute SHA-256 hex digest of a file using constant memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_file_integrity(path: str | os.PathLike[str], expected_sha256: str, expected_size: int | None = None) -> None:
    """Verify file size and SHA-256 digest strictly; raise IntegrityError on mismatch."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    if expected_size is not None:
        actual_size = p.stat().st_size
        if actual_size != expected_size:
            raise IntegrityError(
                f"Size mismatch for {p.name}: expected {expected_size} bytes, got {actual_size} bytes."
            )
    actual_sha = sha256_file(p)
    if actual_sha.lower() != expected_sha256.lower():
        raise IntegrityError(
            f"SHA-256 mismatch for {p.name}: expected {expected_sha256}, got {actual_sha}."
        )


def download_model(
    model_name: str,
    *,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    verify_sha256: bool = True,
) -> tuple[Path, ModelSpec]:
    """Download ONLY the single requested model from Hugging Face and verify its SHA-256."""
    spec = resolve_model_spec(model_name)

    from huggingface_hub import hf_hub_download

    local_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=spec.filename,
            repo_type="model",
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
        )
    )
    if verify_sha256:
        verify_file_integrity(local_path, spec.sha256, spec.size_bytes)
    return local_path, spec
