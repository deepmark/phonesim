"""The scripts and configurations in ``examples/`` run end to end.

Each script runs as a child process with its default arguments, in a
temporary directory, and each configuration through ``phonesim run``. One
whose profile needs a codec this machine lacks skips.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import phonesim
from phonesim import PhoneCallSimulator, cli, save_audio

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Each script and the profile its default arguments build.
DEFAULT_PROFILE = {
    "batch.py": "pstn_narrowband",
    "degrade.py": "voip_to_cellular_narrowband",
    "network_conditions.py": "voip_opus_fullband",
}
CONFIGS = ["voip_opus_fullband_fair.yaml"]


def test_every_example_is_listed():
    assert sorted(p.name for p in EXAMPLES.glob("*.py")) == sorted(DEFAULT_PROFILE)
    assert sorted(p.name for p in EXAMPLES.glob("*.yaml")) == CONFIGS


def _run(script, *args, cwd, **env):
    """Run an example as a child process that imports this checkout's phonesim."""
    root = str(Path(phonesim.__file__).resolve().parents[1])
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)
    return subprocess.run([sys.executable, str(EXAMPLES / script), *args], cwd=cwd, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": path, **env}, timeout=120)


@pytest.mark.parametrize("script, profile", sorted(DEFAULT_PROFILE.items()))
def test_example_runs(script, profile, tmp_path):
    try:
        PhoneCallSimulator(profile=profile)
    except phonesim.CodecUnavailableError as e:  # pragma: no cover - depends on the machine
        pytest.skip(str(e))
    out = _run(script, cwd=tmp_path)
    assert out.returncode == 0, out.stderr


def test_degrade_names_the_profiles_this_machine_can_run(tmp_path):
    """Without ffmpeg and libopus the default profile cannot be built; two profiles need neither."""
    out = _run("degrade.py", cwd=tmp_path, PHONESIM_FFMPEG="/nonexistent", PHONESIM_LIBOPUS="/nonexistent")
    assert out.returncode == 1
    last = out.stderr.splitlines()[-1]
    assert last.startswith("Profiles this machine can run: ")
    assert "pstn_narrowband" in last and "trunk_g711_narrowband" in last and "voip" not in last


@pytest.mark.parametrize("args", [["--profile", "no_such_profile"], ["--in", "missing.wav"]])
def test_degrade_reports_a_bad_argument_without_a_traceback(args, tmp_path):
    out = _run("degrade.py", *args, cwd=tmp_path)
    assert out.returncode == 2 and "Traceback" not in out.stderr


@pytest.mark.parametrize("config", CONFIGS)
def test_config_example_runs_from_the_command_line(config, tmp_path):
    pytest.importorskip("yaml")
    try:
        PhoneCallSimulator.from_config(str(EXAMPLES / config))
    except phonesim.CodecUnavailableError as e:  # pragma: no cover - depends on the machine
        pytest.skip(str(e))
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000)).astype(np.float32)
    save_audio(str(tmp_path / "in.wav"), tone, sr=24000)
    cli.main(["run", "--config", str(EXAMPLES / config), "--in", str(tmp_path / "in.wav"),
              "--out", str(tmp_path / "out.wav"), "--seed", "0"])
    assert (tmp_path / "out.wav").is_file()
