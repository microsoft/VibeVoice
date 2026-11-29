import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_asr_processor():
    package = "_vv_asr_test"
    root = types.ModuleType(package)
    root.__path__ = [str(ROOT / "vibevoice")]
    processors = types.ModuleType(f"{package}.processor")
    processors.__path__ = [str(ROOT / "vibevoice" / "processor")]
    sys.modules[package] = root
    sys.modules[f"{package}.processor"] = processors
    for name in ("audio_utils", "vibevoice_tokenizer_processor", "vibevoice_asr_processor"):
        path = ROOT / "vibevoice" / "processor" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{package}.processor.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{package}.processor.vibevoice_asr_processor"]


def test_post_process_transcription_handles_brace_in_content():
    asr = _load_asr_processor()
    text = (
        '[{"Start time": 0.0, "End time": 1.0, "Speaker ID": 0, '
        '"Content": "He said } loudly"}]'
    )
    assert asr.VibeVoiceASRProcessor.post_process_transcription(None, text) == [
        {
            "start_time": 0.0,
            "end_time": 1.0,
            "speaker_id": 0,
            "text": "He said } loudly",
        }
    ]
