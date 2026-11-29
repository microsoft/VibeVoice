import importlib.util
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
VIBEVOICE = ROOT / "vibevoice"


@pytest.fixture
def processor_module(monkeypatch):
    package = types.ModuleType("vibevoice")
    package.__path__ = [str(VIBEVOICE)]
    monkeypatch.setitem(sys.modules, "vibevoice", package)
    processors = types.ModuleType("vibevoice.processor")
    processors.__path__ = [str(VIBEVOICE / "processor")]
    monkeypatch.setitem(sys.modules, "vibevoice.processor", processors)

    def load(fullname, filename):
        spec = importlib.util.spec_from_file_location(
            fullname, VIBEVOICE / "processor" / filename)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, fullname, module)
        spec.loader.exec_module(module)
        return module

    load("vibevoice.processor.audio_utils", "audio_utils.py")
    load("vibevoice.processor.vibevoice_tokenizer_processor",
         "vibevoice_tokenizer_processor.py")
    return load("vibevoice.processor.vibevoice_processor",
                "vibevoice_processor.py")


def test_sparse_one_based_speaker_ids_normalize_to_zero(processor_module):
    processor = processor_module.VibeVoiceProcessor()
    parsed = processor._parse_script("Speaker 2: hello\nSpeaker 5: world\n")
    assert parsed == [(0, " hello"), (1, " world")]


def test_contiguous_one_based_speaker_ids_still_normalize(processor_module):
    processor = processor_module.VibeVoiceProcessor()
    parsed = processor._parse_script("Speaker 1: hello\nSpeaker 2: world\n")
    assert parsed == [(0, " hello"), (1, " world")]
