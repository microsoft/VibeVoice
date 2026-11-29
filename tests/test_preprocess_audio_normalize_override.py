import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tokenizer_processor_module(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "vibevoice"
    package = types.ModuleType("vibevoice")
    package.__path__ = [str(root)]
    processor_package = types.ModuleType("vibevoice.processor")
    processor_package.__path__ = [str(root / "processor")]
    monkeypatch.setitem(sys.modules, "vibevoice", package)
    monkeypatch.setitem(sys.modules, "vibevoice.processor", processor_package)
    _load_module("vibevoice.processor.audio_utils", root / "processor" / "audio_utils.py")
    return _load_module(
        "vibevoice.processor.vibevoice_tokenizer_processor",
        root / "processor" / "vibevoice_tokenizer_processor.py",
    )


def test_preprocess_audio_normalize_override_normalizes(tokenizer_processor_module):
    processor = tokenizer_processor_module.VibeVoiceTokenizerProcessor(
        normalize_audio=False
    )
    audio = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32)

    processed = processor.preprocess_audio(audio, normalize=True)

    assert not np.allclose(processed, audio)
    assert processor.normalize_audio is False
