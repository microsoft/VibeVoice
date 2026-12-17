import importlib.util
import warnings
from pathlib import Path

import numpy as np

_AUDIO_UTILS_PATH = Path(__file__).resolve().parents[1] / "vibevoice" / "processor" / "audio_utils.py"
_SPEC = importlib.util.spec_from_file_location("vibevoice_audio_utils", _AUDIO_UTILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_AUDIO_UTILS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AUDIO_UTILS)

downmix_to_mono = _AUDIO_UTILS.downmix_to_mono
warn_if_stereo_phase_cancellation = _AUDIO_UTILS.warn_if_stereo_phase_cancellation


def test_warns_on_inverted_stereo_phase_cancellation():
    t = np.linspace(0.0, 1.0, 16000, dtype=np.float32)
    left = np.sin(2.0 * np.pi * 440.0 * t)
    right = -0.98 * left
    stereo = np.stack([left, right], axis=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mono = downmix_to_mono(stereo)

    assert mono.shape == (16000,)
    assert any("phase cancellation" in str(w.message).lower() for w in caught)


def test_no_warning_on_normal_correlated_stereo():
    t = np.linspace(0.0, 1.0, 16000, dtype=np.float32)
    left = np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.9 * left
    stereo = np.stack([left, right], axis=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mono = downmix_to_mono(stereo)

    assert mono.shape == (16000,)
    assert not caught


def test_downmix_handles_channels_first_and_mono():
    t = np.linspace(0.0, 1.0, 1000, dtype=np.float32)
    channels_first = np.stack([t, t], axis=0)
    assert downmix_to_mono(channels_first).shape == (1000,)
    assert downmix_to_mono(t).shape == (1000,)
    assert warn_if_stereo_phase_cancellation(t) is None
