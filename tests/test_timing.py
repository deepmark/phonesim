"""Tests for the drift stages (block-invariant output, logging, length, peak memory, exact positions on long
inputs) and for the edits at the start of a stream."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import phonesim
from phonesim import dsp
from phonesim.core import SimContext
from phonesim.stages import misc, timing

# Past 2**21 samples float32 rounds a position to a quarter sample.
LONG = 2**21 + 4096


def _ctx(sr: int, seed: int = 0, randomize: bool = False) -> SimContext:
    return SimContext(sample_rate=sr, randomize=randomize, generator=torch.Generator().manual_seed(seed))


def _signal(*shape: int, device: str = "cpu") -> torch.Tensor:
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(1)) * 0.3).to(device)


def _drift(x: torch.Tensor, ppm, ctx: SimContext) -> torch.Tensor:
    return timing.ClockDriftStage(ppm=ppm).process(x, ctx)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sr", [8000, 16000])
@pytest.mark.parametrize("ppm", [40.0, -37.0])
def test_blocked_drift_equals_single_block(monkeypatch, channels, sr, ppm):
    x = _signal(1, channels, int(sr * 0.7137))          # not a multiple of the block
    monkeypatch.setattr(timing, "_BLOCK", 1000)
    y_blocked = _drift(x, ppm, _ctx(sr))
    monkeypatch.setattr(timing, "_BLOCK", 10 * x.shape[-1])
    y_single = _drift(x, ppm, _ctx(sr))
    assert torch.equal(y_blocked, y_single)


@pytest.mark.parametrize("seed", [1, 3])                 # draws +26 ppm and -50 ppm
@pytest.mark.parametrize("shape", [(1, 1, 16001), (3, 2, 16001)])
def test_drift_logs_drawn_ppm_and_preserves_length(seed, shape):
    x = _signal(*shape)
    ctx = _ctx(8000, seed, randomize=True)
    y = _drift(x, (-50.0, 50.0), ctx)
    ref = _ctx(8000, seed, randomize=True)
    ppm = ref.uniform(-50.0, 50.0)                        # the stage's single draw
    assert ctx.log[-1] == f"ClockDrift: {ppm:+.0f} ppm"
    assert y.shape == x.shape and y.dtype == x.dtype and not torch.equal(y, x)
    assert torch.equal(torch.rand(4, generator=ctx.generator), torch.rand(4, generator=ref.generator))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_blocked_drift_on_cuda(monkeypatch):
    x = _signal(2, 2, 16001, device="cuda")
    monkeypatch.setattr(timing, "_BLOCK", 1000)
    y_blocked = _drift(x, -37.0, _ctx(16000))
    monkeypatch.setattr(timing, "_BLOCK", 10 * x.shape[-1])
    y_single = _drift(x, -37.0, _ctx(16000))
    assert y_blocked.device == x.device and y_blocked.shape == x.shape
    assert torch.equal(y_blocked, y_single)


_PEAK_RSS_KB = """
import torch
from phonesim.core import SimContext
from phonesim.stages.timing import ClockDriftStage

def hwm_kb():
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("VmHWM:"))

x = torch.randn(1, 1, 16000 * 60, generator=torch.Generator().manual_seed(0)) * 0.3
before = hwm_kb()
ClockDriftStage(ppm=40.0).process(x, SimContext(sample_rate=16000, randomize=False))
print(hwm_kb() - before)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/status")
def test_drift_peak_memory_is_bounded():
    root = str(Path(phonesim.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)}
    out = subprocess.run([sys.executable, "-c", _PEAK_RSS_KB], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert int(out.stdout) < 300 * 1024, f"peak RSS grew by {int(out.stdout) // 1024} MB"


def _sine(n: int, f: float, sr: int) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float64)
    return torch.sin(2 * math.pi * f / sr * t).float().view(1, 1, -1)


def _linear_reference(x: np.ndarray, size: int) -> np.ndarray:
    """``F.interpolate(mode="linear", align_corners=False)`` in float64."""
    t = len(x)
    src = np.clip((np.arange(size) + 0.5) * t / size - 0.5, 0, t - 1)
    return np.interp(src, np.arange(t), x.astype(np.float64))


@pytest.mark.parametrize("ppm", [40.0, -37.0])
def test_clock_drift_stays_exact_on_long_input(ppm):
    sr, f = 8000, 200.0
    ratio = 1.0 + ppm * 1e-6
    y = _drift(_sine(LONG, f, sr), ppm, _ctx(sr))[0, 0].double()
    end = min(LONG, round(LONG * ratio)) - 64            # before the end padding, with full kernel support
    m = torch.arange(end - 4096, end, dtype=torch.float64)
    want = torch.sin(2 * math.pi * f / sr * m / ratio)
    assert float((y[end - 4096:end] - want).abs().max()) < 1e-3


@pytest.mark.parametrize("drift", [(0.003, 0.0031), (-0.0041, -0.004)])
def test_speed_drift_stays_exact_on_long_input(drift):
    sr = 16000
    x = _sine(LONG, 100.0, sr)
    y = misc.SpeedDriftStage(max_drift=drift).process(x, _ctx(sr))[0, 0].double().numpy()
    size = max(2, round(LONG * (1.0 + sum(drift) / 2)))  # the stage's nominal drift
    ref = _linear_reference(x[0, 0].numpy(), size)
    n = min(LONG, size)
    assert np.abs(y[n - 4096:n] - ref[n - 4096:n]).max() < 1e-5


@pytest.mark.parametrize("t, size", [(1000, 1000), (1000, 1003), (8000, 7970), (4000, 2000), (3000, 9000), (5, 2)])
def test_linear_resize_matches_float64_reference(t, size):
    x = torch.randn(2, 1, t, generator=torch.Generator().manual_seed(1))
    y = dsp.linear_resize(x, size)
    assert y.shape == (2, 1, size) and y.dtype == x.dtype
    for row in range(2):
        assert np.abs(y[row, 0].double().numpy() - _linear_reference(x[row, 0].numpy(), size)).max() < 1e-6
    if size == t:
        assert torch.equal(y, x)


def test_linear_resize_is_block_invariant(monkeypatch):
    x = torch.randn(2, 3, 30011, generator=torch.Generator().manual_seed(2))
    whole = dsp.linear_resize(x, 30131)
    monkeypatch.setattr(dsp, "_LINEAR_BLOCK", 777)
    assert torch.equal(dsp.linear_resize(x, 30131), whole)


START_SR = 16000


def _start(x: torch.Tensor, seed: int = 0, randomize: bool = False, **kw):
    ctx = _ctx(START_SR, seed, randomize)
    return timing.PlayoutStartStage(**kw).process(x, ctx), ctx.log


def _stream(first: torch.Tensor) -> torch.Tensor:
    """``[1, 2, T]``: ``first`` (1 s) and then 1 s of noise; the second channel holds each sample's own index."""
    noise = 0.1 * torch.randn(START_SR, generator=torch.Generator().manual_seed(1))
    return torch.stack([torch.cat([first, noise]), torch.arange(2.0 * START_SR)]).unsqueeze(0)


def _tone(match: float = 1.0) -> torch.Tensor:
    """1 s of a voice-like tone with a period of 12.5 ms, the only one within reach of a splice; adjacent
    periods correlate by ``match``."""
    n = torch.arange(START_SR, dtype=torch.float64)
    tone = 0.2 * sum(torch.sin(2 * math.pi * k * n / 200) / k for k in range(1, 6))
    odd = torch.sin(2 * math.pi * 3.5 * n / 200)                     # changes sign from one period to the next
    return (tone + odd * ((1 - match) / (1 + match) * tone.pow(2).mean() / odd.pow(2).mean()).sqrt()).float()


@pytest.mark.parametrize("first, did, lag", [
    (_tone(),
     "6 stretches +75.0 ms, 4 cuts -50.0 ms, lag 25.00 ms (400 samples) from 730 ms, edits +12.50@75.00 +12.50@122.50 "
     "+12.50@170.00 +12.50@217.50 +12.50@265.00 +12.50@312.50 -12.50@500.00 -12.50@572.50 -12.50@645.00 "
     "-12.50@717.50", 400),
    (torch.zeros(START_SR),
     "9 stretches +22.5 ms, 0 cuts -0.0 ms, lag 22.50 ms (360 samples) from 535 ms, edits +2.50@75.00 +2.50@132.50 "
     "+2.50@190.00 +2.50@247.50 +2.50@305.00 +2.50@362.50 +2.50@420.00 +2.50@477.50 +2.50@535.00", 360),
    (torch.cat([0.1 * torch.randn(1760, generator=torch.Generator().manual_seed(3)), _tone()[1760:]]),  # 110 ms of noise
     "6 stretches +75.0 ms, 4 cuts -50.0 ms, lag 25.00 ms (400 samples) from 730 ms, edits +12.50@125.00 +12.50@172.50 "
     "+12.50@220.00 +12.50@267.50 +12.50@315.00 +12.50@362.50 -12.50@500.00 -12.50@572.50 -12.50@645.00 "
     "-12.50@717.50", 400),
], ids=["speech", "silence", "late speech"])
def test_playout_start_stretches_then_cuts_and_then_rests(first, did, lag):
    x = _stream(first)
    y, log = _start(x)
    assert log == ["PlayoutStart: stretch_ms=70.0, settle_ms=30.0, " + did]
    assert y.shape == x.shape and y.dtype == x.dtype
    late, lagged = torch.arange(x.shape[-1]) - y[0, 1], 0            # samples by which the output lags the input
    for size, at in re.findall(r"([+-][\d.]+)@([\d.]+)", did):       # each edit is where and what the log says
        u, d = round(float(at) * 16), round(float(size) * 16)
        assert late[u + lagged - max(-d, 0) - 32] == lagged and late[u + lagged + max(d, 0) + 16] == lagged + d
        lagged += d
    assert float((y[0, 0, :START_SR] - x[0, 0, :START_SR]).abs().max()) < 1e-6     # whole periods: the tone is the tone
    assert torch.equal(y[..., START_SR + lag:], x[..., START_SR:-lag])              # after the start: the input, later


@pytest.mark.parametrize("settle_ms, did, slope", [
    (30.0, "9 stretches +22.5 ms, 0 cuts", 1.0), (10.0, "9 stretches +22.5 ms, 6 cuts", 2.0),
], ids=["stretches", "cuts"])
def test_playout_start_splices_without_a_step(settle_ms, did, slope):
    x = torch.linspace(0.1, 0.9, 2 * START_SR).view(1, 1, -1)       # every 2.5 ms piece matches the one before it
    y, log = _start(x, settle_ms=settle_ms)
    assert did in log[0]
    # A stretch runs back over one sample step; a cut plays two pieces in the time of one, at twice the slope.
    assert float(y.diff().abs().max()) <= float(x.diff().abs().max()) * slope * 1.03


@pytest.mark.parametrize("seed", [1, 3, 8])                         # draws 67.6 and 32.8, 60.0 and 31.1, 66.0 and 38.5
def test_playout_start_draws_its_two_values_first_whatever_the_clip_length(seed):
    ref = _ctx(START_SR, seed, randomize=True)
    stretch, settle = ref.uniform(60.0, 70.0), ref.uniform(30.0, 40.0)     # the stage's two draws, in this order
    after = torch.rand(4, generator=ref.generator)
    up = 5 if stretch <= 62.5 else 6                                 # periods of 12.5 ms until the lag is stretch_ms
    down = sum(12.5 * k >= settle for k in range(3, up + 1))         # and back while it is settle_ms or more
    x, outs, ranges = _stream(_tone()), [], {"stretch_ms": (60.0, 70.0), "settle_ms": (30.0, 40.0)}
    for n in (2 * START_SR, 2 * START_SR - 1, START_SR + START_SR // 2):
        ctx = _ctx(START_SR, seed, randomize=True)
        outs.append(timing.PlayoutStartStage(**ranges).process(x[..., :n], ctx))
        assert ctx.log[0].startswith(
            f"PlayoutStart: stretch_ms={stretch:.1f}, settle_ms={settle:.1f}, {up} stretches +{12.5 * up:.1f} ms, "
            f"{down} cuts -{12.5 * down:.1f} ms, lag {12.5 * (up - down):.2f} ms ")
        assert torch.equal(torch.rand(4, generator=ctx.generator), after)
    assert all(torch.equal(o, outs[0][..., :o.shape[-1]]) for o in outs)
    line = _start(x, seed=seed, **ranges)[1][0]                      # randomize=False: the midpoints
    assert "stretch_ms=65.0, settle_ms=35.0, 6 stretches +75.0 ms, 4 cuts " in line


def test_playout_start_off_returns_the_input_and_no_cut_runs_ahead_of_it():
    x = _stream(_tone())
    y, log = _start(x, stretch_ms=0.0)
    assert y is x and log == ["PlayoutStart: stretch_ms=0.0, settle_ms=30.0, no edit"]
    y, log = _start(x, settle_ms=0.0)                                # cut all the way back, and no further
    assert "6 cuts -75.0 ms, lag 0.00 ms (0 samples) from 875 ms" in log[0]
    assert torch.equal(y[..., START_SR:], x[..., START_SR:])
    noise = x[0, 0, START_SR:]                                       # no period repeats from 0.45 to 1.9 s:
    late = torch.cat([_tone()[:7200], noise, noise[:7200], _tone(), _tone()])      # one cut, then the 2 s bound
    assert "6 stretches +75.0 ms, 1 cuts -12.5 ms, lag 62.50 ms (1000 samples)" in _start(late.view(1, 1, -1))[1][0]


@pytest.mark.parametrize("x, edited", [
    (_tone(match=0.92), True), (_tone(match=0.88), False),           # loud: adjacent periods must correlate above 0.9
    (0.025, False), (0.022, True),                                   # noise above and below -32.5 dBFS: quiet is edited
], ids=["matching", "not matching", "loud noise", "quiet noise"])
def test_playout_start_edits_only_matching_or_quiet_periods(x, edited):
    if isinstance(x, float):
        x = x * ((torch.rand(START_SR, generator=torch.Generator().manual_seed(2)) < 0.5).float() * 2 - 1)
    x = x.view(1, 1, -1)
    y, log = _start(x)
    assert log[0].endswith("no edit") != edited and (y is x) != edited


def test_playout_start_takes_each_row_as_its_own_stream():
    a, b = _stream(_tone()), _stream(torch.zeros(START_SR))
    y, log = _start(torch.cat([a, b]))
    assert torch.equal(y[:1], _start(a)[0]) and torch.equal(y[1:], _start(b)[0])
    assert log == [_start(a)[1][0] + " (row 0 of 2)"]
    noisy = torch.cat([a[:, :1], 3.0 * b[:, :1].roll(START_SR, -1)], dim=1)    # the first channel decides, not the mean
    assert _start(noisy)[1] == _start(a)[1] and _start(noisy.flip(1))[1] != _start(a)[1]
    loud = a.flip(-1)                                                # starts with the noise: the first row gets no edit
    y, log = _start(torch.cat([loud, a]))
    assert log[0].endswith("no edit (row 0 of 2)") and torch.equal(y[:1], loud) and torch.equal(y[1:], _start(a)[0])
