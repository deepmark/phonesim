"""The scripts in ``examples/`` run end to end.

Each runs as a child process with its default arguments, in a temporary
directory. One whose default profile needs a codec this machine lacks skips.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import phonesim
from phonesim import PhoneCallSimulator

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# Each script and the profile its default arguments build.
DEFAULT_PROFILE = {"degrade.py": "voip_to_cellular_narrowband"}


def test_every_example_is_listed():
    assert sorted(p.name for p in EXAMPLES.glob("*.py")) == sorted(DEFAULT_PROFILE)


@pytest.mark.parametrize("script, profile", sorted(DEFAULT_PROFILE.items()))
def test_example_runs(script, profile, tmp_path):
    try:
        PhoneCallSimulator(profile=profile)
    except phonesim.CodecUnavailableError as e:  # pragma: no cover - depends on the machine
        pytest.skip(str(e))
    root = str(Path(phonesim.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)}
    out = subprocess.run([sys.executable, str(EXAMPLES / script)], cwd=tmp_path, capture_output=True, text=True,
                         env=env, timeout=120)
    assert out.returncode == 0, out.stderr
