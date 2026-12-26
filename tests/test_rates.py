"""Sample-rate contracts of the library API.

An unset output rate is the input rate. ``save_audio`` without ``sr`` and the
analysis functions without ``sample_rate`` raise ``TypeError``. A
``ResampleStage`` whose ``from_sr`` disagrees with the signal it receives raises
``ValueError``. Native G.711 only, so no ffmpeg build is needed; the chain walk
builds every profile without running a codec.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import soundfile as sf

from phonesim import (
    CodecStage,
    PhoneCallPipeline,
    PhoneCallSimulator,
    ResampleStage,
    analyze_channel,
    build_profile,
    plot_channel,
    save_audio,
)
from phonesim import profiles as P
from phonesim.config import pipeline_from_config
from tests.test_versions import all_codecs_available

RATES = (8000, 16000, 24000, 32000, 44100, 48000)


def _tone(sr: int, seconds: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def _g711(from_sr=None) -> list:
    """Resample to 8 kHz, then native G.711."""
    return [ResampleStage(from_sr, 8000), CodecStage("g711_ulaw", backend="native")]


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


# Each builds a pipeline from ``sr`` with the output rate unset.
UNSET_OUTPUT = {
    "PhoneCallSimulator": lambda sr: PhoneCallSimulator(input_sample_rate=sr, profile="pstn_narrowband"),
    "PhoneCallPipeline": lambda sr: PhoneCallPipeline(_g711(), input_sample_rate=sr),
    "build_profile": lambda sr: build_profile("pstn_narrowband", input_sr=sr),
    "from_config": lambda sr: PhoneCallSimulator.from_config({"profile": "pstn_narrowband", "input_sr": sr}),
}


@pytest.mark.parametrize("sr", [16000, 44100])
@pytest.mark.parametrize("how", sorted(UNSET_OUTPUT))
def test_unset_output_rate_is_the_input_rate(no_warnings, how, sr):
    built = UNSET_OUTPUT[how](sr)
    if how == "build_profile":
        assert built.stages[-1].to_sr == sr
    else:
        assert built.output_sample_rate == sr
        assert len(built(_tone(sr), seed=0)) == len(_tone(sr))


def test_unset_output_rate_at_24k_does_not_warn(no_warnings):
    assert PhoneCallSimulator(profile="pstn_narrowband").output_sample_rate == 24000
    assert PhoneCallPipeline(_g711()).output_sample_rate == 24000
    assert build_profile("pstn_narrowband").stages[-1].to_sr == 24000
    assert pipeline_from_config({"profile": "pstn_narrowband"})[1:] == (24000, 24000)


@pytest.mark.parametrize("sr", [8000, 44100, 48000])
def test_explicit_output_rate_does_not_warn(no_warnings, sr):
    sim = PhoneCallSimulator(input_sample_rate=sr, output_sample_rate=sr, profile="pstn_narrowband")
    assert sim.pipeline.stages[-1].to_sr == sr
    assert len(sim(_tone(sr), seed=0)) == len(_tone(sr))


def test_save_audio_without_sr_raises(tmp_path):
    path = tmp_path / "a.wav"
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'sr'"):
        save_audio(str(path), _tone(16000))
    with pytest.raises(TypeError, match="^save_audio needs sr, the rate x is at"):
        save_audio(str(path), _tone(16000), sr=None)
    assert not path.exists()


def test_save_audio_with_sr_does_not_warn(tmp_path, no_warnings):
    save_audio(str(tmp_path / "a.wav"), _tone(16000), sr=16000)
    assert sf.info(str(tmp_path / "a.wav")).samplerate == 16000


def test_analyze_channel_without_sample_rate_raises():
    x = _tone(16000)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'sample_rate'"):
        analyze_channel(x, x, compute_pesq=False, compute_stoi=False)
    with pytest.raises(TypeError, match="^analyze_channel needs sample_rate, the rate both signals are at"):
        analyze_channel(x, x, sample_rate=None, compute_pesq=False, compute_stoi=False)


def test_plot_channel_without_sample_rate_raises(tmp_path):
    x = _tone(16000)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'sample_rate'"):
        plot_channel(x, x, path=str(tmp_path / "p.png"))
    with pytest.raises(TypeError, match="^plot_channel needs sample_rate, the rate both signals are at"):
        plot_channel(x, x, sample_rate=None, path=str(tmp_path / "p.png"))
    assert not (tmp_path / "p.png").exists()


# --------------------------------------------------------------------------- #
# ResampleStage.from_sr
# --------------------------------------------------------------------------- #
def test_from_sr_mismatch_raises_and_names_both_rates():
    pipe = PhoneCallPipeline(_g711(24000), input_sample_rate=16000, output_sample_rate=16000)
    with pytest.raises(ValueError, match=r"^Resample->8000: from_sr 24000 Hz disagrees with the 16000 Hz "
                                         r"signal it receives \(.*\)$"):
        pipe(_tone(16000), seed=0)


def test_later_stage_from_sr_is_checked_against_the_previous_to_sr():
    pipe = PhoneCallPipeline([ResampleStage(24000, 16000), ResampleStage(8000, 24000)])
    with pytest.raises(ValueError, match=r"^Resample->24000: from_sr 8000 Hz disagrees with the 16000 Hz"):
        pipe(_tone(24000), seed=0)


def test_from_sr_is_checked_when_the_signal_is_already_at_to_sr():
    pipe = PhoneCallPipeline([ResampleStage(24000, 8000)], input_sample_rate=8000, output_sample_rate=8000)
    with pytest.raises(ValueError, match="from_sr 24000 Hz disagrees with the 8000 Hz"):
        pipe(_tone(8000), seed=0)


@pytest.mark.parametrize("sr", RATES)
def test_from_sr_none_takes_any_rate(no_warnings, sr):
    pipe = PhoneCallPipeline(_g711(), input_sample_rate=sr, output_sample_rate=sr)
    assert len(pipe(_tone(sr), seed=0)) == len(_tone(sr))


def test_config_from_sr_is_checked():
    sim = PhoneCallSimulator.from_config({"input_sr": 16000, "output_sr": 16000, "stages": [
        {"type": "ResampleStage", "from_sr": 24000, "to_sr": 8000},
        {"type": "CodecStage", "codec": "g711_ulaw", "backend": "native"},
    ]})
    with pytest.raises(ValueError, match="from_sr 24000 Hz disagrees with the 16000 Hz"):
        sim(_tone(16000), seed=0)


def test_from_sr_given_as_a_string_is_a_rate(no_warnings):
    # YAML loads a quoted from_sr as a string; to_sr and the config rates were always int()-ed.
    sim = PhoneCallSimulator.from_config({"input_sr": 16000, "output_sr": 16000, "stages": [
        {"type": "ResampleStage", "from_sr": "16000", "to_sr": 8000},
        {"type": "CodecStage", "codec": "g711_ulaw", "backend": "native"},
    ]})
    sim(_tone(16000), seed=0)


def test_from_sr_that_is_not_a_rate_is_a_mismatch():
    # A value like "16k" is no rate; the mismatch error names it.
    pipe = PhoneCallPipeline(_g711("16k"), input_sample_rate=16000, output_sample_rate=16000)
    with pytest.raises(ValueError, match="from_sr 16k Hz disagrees with the 16000 Hz"):
        pipe(_tone(16000), seed=0)


VARIANTS = [(key, {}) for key in sorted(P._REGISTRY)]
VARIANTS += [("voip_to_cellular_wideband@1", {"second_transcode": True})]
VARIANTS += [("trunk_to_cellular_narrowband@1", {"codec": "amr_wb"})]
VARIANTS += [("voip_opus_fullband@1", {"stream_start": True})]
VARIANTS += [("voip_opus_wideband@1", {"internal_sr": sr}) for sr in (8000, 12000, 24000, 48000)]


def test_builtin_chains_line_up_at_every_rate():
    """Each ResampleStage's from_sr is the rate the signal reaches it at, so no profile raises."""
    with all_codecs_available():
        for (key, params), input_sr, output_sr in [(v, i, o) for v in VARIANTS for i in RATES for o in RATES]:
            rate = input_sr
            for stage in build_profile(key, input_sr=input_sr, output_sr=output_sr, **params).stages:
                if isinstance(stage, ResampleStage):
                    assert stage.from_sr == rate, (key, params, input_sr, output_sr, stage.name)
                    rate = stage.to_sr
            assert rate == output_sr, (key, params, input_sr, output_sr)
