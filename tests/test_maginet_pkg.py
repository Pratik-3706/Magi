"""Comprehensive functional, packaging, and security test suite for `maginet`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile

import pytest
import torch

import maginet
from maginet import (
    IntegrityError,
    Solver,
    list_models,
    magi,
    magi_flash,
    magi_full,
    magi_open,
)
from maginet._cube import parse_scramble
from maginet._model import _validate_config, load_safetensors_checkpoint
from maginet.cli import main as cli_main
from maginet.registry import resolve_model_spec, verify_file_integrity

WCA_SCRAMBLE = "R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2"


# ---------------------------------------------------------------------------
# 1. Security & Anti-Exploit Tests
# ---------------------------------------------------------------------------

def test_static_security_audit_no_dangerous_apis():
    """Audit every Python file in `maginet/` to guarantee zero pickle/eval/exec/subprocess/torch.load."""
    pkg_dir = Path(maginet.__file__).parent
    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    forbidden_imports = {"pickle", "cPickle", "dill", "marshal", "subprocess", "shelve"}

    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, f"Forbidden import {node.module} in {py_file}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in forbidden_calls, f"Forbidden call {node.func.id} in {py_file}"
                elif isinstance(node.func, ast.Attribute):
                    # Explicitly block torch.load and os.system / os.popen
                    if isinstance(node.func.value, ast.Name):
                        pair = (node.func.value.id, node.func.attr)
                        assert pair not in {("torch", "load"), ("os", "system"), ("os", "popen")}, (
                            f"Forbidden call {pair} in {py_file}"
                        )


def test_refuses_pickle_and_pt_checkpoints(tmp_path: Path):
    fake_pt = tmp_path / "evil.pt"
    fake_pt.write_bytes(b"not a safe tensor")
    with pytest.raises(ValueError, match="safetensors"):
        load_safetensors_checkpoint(fake_pt, torch.device("cpu"))


def test_refuses_path_traversal_and_unknown_models():
    for bad in ("../../etc/passwd", "https://evil.example/model.pt", "v3.6/../secret", ""):
        with pytest.raises(ValueError):
            resolve_model_spec(bad)


def test_sha256_tamper_detection(tmp_path: Path):
    f = tmp_path / "artifact.safetensors"
    f.write_bytes(b"legitimate-weights")
    with pytest.raises(IntegrityError):
        verify_file_integrity(f, expected_sha256="0" * 64)
    with pytest.raises(IntegrityError):
        verify_file_integrity(f, expected_sha256="0" * 64, expected_size=999)


def test_strict_scramble_and_bound_validation():
    assert parse_scramble("R U' F2") == [2, 1, 4, 4]
    assert parse_scramble(["R", "U\u2019", "F2"]) == [2, 1, 4, 4]

    for bad in ("R U; rm -rf /", "R X U", "R3", "U" * 5000, " ".join(["R"] * 600)):
        with pytest.raises(ValueError):
            parse_scramble(bad)

    with pytest.raises(TypeError):
        parse_scramble(12345)  # type: ignore[arg-type]

    s = Solver(model="v3.6", mode="8x3", device="cpu; id")
    with pytest.raises(ValueError):
        s.load(checkpoint=Path("nonexistent.safetensors"))


def test_strict_model_config_bounds():
    with pytest.raises(ValueError):
        _validate_config({"hidden_dim": 999999})
    with pytest.raises(ValueError):
        _validate_config({"hidden_dim": 1280, "evil_key": 1})
    with pytest.raises(ValueError):
        _validate_config("not-a-dict")


# ---------------------------------------------------------------------------
# 2. Lazy Per-Model Download Invariants
# ---------------------------------------------------------------------------

def test_import_is_lazy_and_downloads_nothing():
    # Importing maginet must never eagerly load presets
    s_default = Solver(model="v3.6", mode="8x3")
    s_flash = Solver(model="flash", mode="flash")
    assert not s_default.is_loaded
    assert not s_flash.is_loaded
    models = list_models()
    assert set(models.keys()) >= {"v3.6", "flash", "v3.5", "v2.5"}


def test_selective_single_model_download(monkeypatch):
    """Verify each preset requests ONLY its own single file from Hugging Face."""
    requested: list[str] = []

    def fake_download(**kwargs):
        requested.append(kwargs["filename"])
        raise RuntimeError("STOP_AFTER_RECORD")

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    with pytest.raises(RuntimeError, match="STOP_AFTER_RECORD"):
        Solver(model="flash", mode="flash").load()
    assert requested == ["onnx/magi_v36_open_int8.onnx"]

    requested.clear()
    with pytest.raises(RuntimeError, match="STOP_AFTER_RECORD"):
        Solver(model="v3.6", mode="8x3").load()
    assert requested == ["checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors"]


# ---------------------------------------------------------------------------
# 3. Live End-to-End Verification (All 4 Presets + A->B Repainting + CLI)
# ---------------------------------------------------------------------------

def test_live_all_presets_and_repainting():
    # 1. magi_flash (62.2 MB INT8 ONNX on CPU)
    r_flash = magi_flash.solve(WCA_SCRAMBLE)
    assert r_flash.solved and r_flash.verified
    assert 0 < r_flash.qtm <= 80

    # 2. magi (v3.6 8x3)
    r_magi = magi.solve(WCA_SCRAMBLE)
    assert r_magi.solved and r_magi.verified
    assert 0 < r_magi.qtm <= 80

    # 3. magi_open (reuses exact same loaded v3.6 engine, zero duplicate download)
    r_open = magi_open.solve(WCA_SCRAMBLE)
    assert r_open.solved and r_open.verified
    assert magi_open._torch_engine is magi._torch_engine

    # 4. magi_full (48x3, reuses exact same engine)
    r_full = magi_full.solve(WCA_SCRAMBLE)
    assert r_full.solved and r_full.verified
    assert magi_full._torch_engine is magi._torch_engine

    # 5. Arbitrary A -> B Repainting (Scramble -> Checkerboard)
    r_ab = magi.solve(WCA_SCRAMBLE, target="U2 D2 R2 L2 F2 B2")
    assert r_ab.solved and r_ab.verified

    # 6. CLI smoke test
    assert cli_main(["--list-models"]) == 0
    assert cli_main(["--preset", "flash", "--json", "R U R' U'"]) == 0
