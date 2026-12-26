"""Playout timing: adaptive jitter buffer, the start of a stream and clock drift."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from phonesim.core import SimContext, Stage, fit_length, resolve_range
from phonesim.stages.packet import _conceal, _frame, _unframe

# Output samples interpolated per iteration in ClockDriftStage; bounds the
# [B*C, _BLOCK, 32] gather that would otherwise scale with the clip length.
_BLOCK = 65536


def _ola_stretch(frame: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """One frame of expansion: cross-fade the preceding frame into the current."""
    n = frame.shape[-1]
    w = torch.linspace(0.0, 1.0, n, device=frame.device, dtype=frame.dtype)
    return prev * (1.0 - w) + frame * w


class PlayoutBufferStage(Stage):
    """Adaptive jitter buffer at the receiver.

    Late packets arrive in bursts (a two-state chain, like loss) and are
    concealed. Buffer under-runs and over-runs are per-frame events at
    ``adapt_rate``: an under-run expands time by one frame (overlap-added,
    not spliced), an over-run drops one frame. Expansions and drops
    alternate, starting with an expansion, so the output is one frame late
    from an expansion to the next drop and aligned otherwise, and every event
    is logged. Length preserving.
    """

    def __init__(self, frame_ms=20.0, late_rate=0.01, burst_probability=0.3, adapt_rate=0.002, name=None):
        super().__init__(name=name or "PlayoutBuffer")
        self.frame_ms = frame_ms
        self.late_range = resolve_range(late_rate)
        self.burst_probability = burst_probability
        self.adapt_range = resolve_range(adapt_rate)

    def _late_mask(self, nframes: int, rate: float, ctx: SimContext, device) -> torch.Tensor:
        stay = min(max(self.burst_probability, 0.0), 0.95)
        p_enter = min(rate * (1.0 - stay) / max(1e-6, 1.0 - rate), 1.0)
        mask = torch.ones(nframes, device=device)
        bad = False
        for i in range(nframes):
            u = torch.rand((), generator=ctx.generator).item()
            if bad:
                mask[i] = 0.0
                bad = u >= (1.0 - stay)
            elif u < p_enter:
                bad = True
        return mask

    def process(self, x: torch.Tensor, ctx: SimContext) -> torch.Tensor:
        sr = ctx.sample_rate
        fl = max(1, int(sr * self.frame_ms / 1000.0))
        frames, t = _frame(x, fl)
        b, c, nframes, _ = frames.shape

        late_rate = ctx.uniform(*self.late_range)
        adapt = ctx.uniform(*self.adapt_range)
        mask = self._late_mask(nframes, late_rate, ctx, x.device) if late_rate > 0 else torch.ones(nframes, device=x.device)
        out = _conceal(frames, mask) if late_rate > 0 else frames

        events = []
        if adapt > 0:
            u = ctx.rand((nframes,), device=x.device)
            idx = torch.nonzero(u < adapt).flatten().tolist()
            pieces, i0, expanded = [], 0, 0
            for k, i in enumerate(idx):
                pieces.append(out[:, :, i0:i])
                if k % 2 == 0:                                   # under-run: expand
                    prev = out[:, :, i - 1] if i > 0 else torch.zeros_like(out[:, :, 0])
                    pieces.append(_ola_stretch(out[:, :, i], prev).unsqueeze(2))
                    pieces.append(out[:, :, i:i + 1])
                    expanded += 1
                    events.append(f"+{i}")
                else:                                            # over-run: drop
                    events.append(f"-{i}")
                i0 = i + 1
            pieces.append(out[:, :, i0:])
            out = torch.cat(pieces, dim=2)
            if out.shape[2] > nframes:
                out = out[:, :, :nframes]
            elif out.shape[2] < nframes:
                out = F.pad(out, (0, 0, 0, nframes - out.shape[2]))

        ctx.log.append(
            f"{self.name}: late_rate={late_rate:.3f}, concealed {int((mask == 0).sum().item())} frames, "
            f"adapt_rate={adapt:.6f}, adapt events {' '.join(events) if events else 'none'}"
        )
        return _unframe(out, t)


# Start of a stream in NetEq, the jitter buffer of the WebRTC source
# (modules/audio_coding/neteq); times in ms. The stage's defaults are
# kStartDelayMs (delay_manager.cc, 80) and kBucketSizeMs
# (underrun_optimizer.cc, 20) + kDelayAdjustmentGranularityMs
# (decision_logic.cc, 20), each less one pull.
_PULL_MS = 10.0             # one decision per pull: NetEqImpl::kOutputSizeMs
_SPACING_MS = 60.0          # from the start or an edit to the next: DecisionLogic::kMinTimescaleInterval + 1 pulls
_HOLD_MS = 560.0            # first delay estimate: over DelayManager resample_interval_ms (500) after the 3rd 20 ms packet
_SPLICE_MS = 15.0           # splice point in the 30 ms it edits: TimeStretch::Process
_PERIOD_MS = (2.5, 14.875)  # 20 to 119 samples per 8 kHz of rate: TimeStretch::Process (kMinLag, kCorrelationLen)
_MATCH_MS = 12.5            # TimeStretch::kCorrelationLen
_MIN_CORRELATION = 0.9      # TimeStretch::kCorrelationThreshold
_QUIET_POWER = 8 * 75000 / 32768.0 ** 2   # mean square re full scale: TimeStretch::SpeechDetection
_WINDOW_MS = 2000.0         # no decision later than this: the stage's own bound, not NetEq's


def _period(x: torch.Tensor, u: int, sr: int) -> tuple[int, bool]:
    """Pitch period at sample ``u`` of ``x`` (``[T]``) and whether to splice there.

    The period is the shift, 2.5 to 14.875 ms, at which the 12.5 ms after
    ``u`` correlate most with the signal before them. A splice is made where
    the periods before and after ``u`` correlate above 0.9, or are quiet.
    """
    lo, hi = (int(ms * sr / 1000.0) for ms in _PERIOD_MS)
    n = int(_MATCH_MS * sr / 1000.0)
    corr = F.conv1d(x[u - hi:u + n].view(1, 1, -1), x[u:u + n].view(1, 1, -1)).flatten().flip(0)   # [shift]
    period = lo + int(corr[lo:].argmax())
    a, b = x[u - period:u], x[u:u + period]
    ea, eb = a.pow(2).sum(), b.pow(2).sum()
    quiet = bool((ea + eb) / (2 * period) <= _QUIET_POWER)
    return period, quiet or bool((a * b).sum() > _MIN_CORRELATION * (ea * eb).sqrt())


def _splice(x: torch.Tensor, edits: list[tuple[int, int]]) -> torch.Tensor:
    """``x`` (``[C, T]``) with ``|d|`` samples repeated (``d > 0``) or cut (``d < 0``) at each ``(u, d)``."""
    pieces, done = [], 0
    for u, d in edits:
        n = abs(d)
        a, b = (u, u - n) if d > 0 else (u - n, u)           # play on to a, fade from x[a:] into x[b:], go on at b + n
        pieces += [x[:, done:a], _ola_stretch(x[:, b:b + n], x[:, a:a + n])]
        done = b + n
    return torch.cat(pieces + [x[:, done:]], dim=-1)


class PlayoutStartStage(Stage):
    """Start of a stream at a jitter buffer that time-scales speech (NetEq).

    Such a receiver plays the first packet at once and has no estimate of the
    path for the first 0.56 s. Until then it builds its buffer up: it repeats
    one pitch period, at most once per 60 ms, while the output lags the input
    by less than ``stretch_ms``. After that it cuts one period at a time
    while the lag is ``settle_ms`` or more, then leaves the signal alone; no
    edit is decided later than 2 s into the stream. Either limit is a number
    or a ``(low, high)`` range drawn per call; the defaults are NetEq's
    limits on a path without jitter. Each edit is a linear cross-fade between
    two adjacent periods (2.5 to 14.9 ms), made where they correlate above
    0.9 or are quiet (at or below -32.5 dBFS), and is logged with its place
    in the input. The stream starts at the first input sample, so a signal
    that starts with a second of silence has all or nearly all its edits
    there. The lag that is left stays, and that much of the end of the input
    is dropped: less than ``settle_ms`` once the cuts are through, up to
    ``stretch_ms`` plus one period if the clip or the 2 s end first. Length
    preserving. ``stretch_ms=0`` returns the input. Each batch row is a
    stream of its own, edited where its first channel allows; the log line
    lists the edits of the first row.
    """

    def __init__(self, stretch_ms=70.0, settle_ms=30.0, name=None):
        super().__init__(name=name or "PlayoutStart")
        self.stretch_range = resolve_range(stretch_ms)
        self.settle_range = resolve_range(settle_ms)

    def _edits(self, x: torch.Tensor, sr: int, stretch: float, settle: float) -> list[tuple[int, int]]:
        """``(splice sample, samples added)`` for each edit of ``x`` (``[T]``), in order."""
        pull, spacing, hold, half, end = (int(round(ms * sr / 1000.0)) for ms in (
            _PULL_MS, _SPACING_MS, _HOLD_MS, _SPLICE_MS, _WINDOW_MS))
        edits, lag, t = [], 0, spacing                       # lag: samples the output is behind the input
        while t < end and (t < hold or lag >= settle * sr / 1000.0):
            sign = 1 if t < hold else -1
            u = t - lag + half                               # 15 ms into what is played next
            if u + half > x.shape[-1]:
                break
            if sign < 0 or lag < stretch * sr / 1000.0:
                period, clean = _period(x, u, sr)
                if clean and (sign > 0 or period <= lag):
                    edits.append((u, sign * period))
                    lag += sign * period
                    t += spacing
                    continue
            t += pull                                        # look again at the next pull
        return edits

    def process(self, x: torch.Tensor, ctx: SimContext) -> torch.Tensor:
        sr = ctx.sample_rate
        stretch = ctx.uniform(*self.stretch_range)
        settle = ctx.uniform(*self.settle_range)
        edits = [self._edits(row[0], sr, stretch, settle) for row in x]

        line, first, ms = f"{self.name}: stretch_ms={stretch:.1f}, settle_ms={settle:.1f}, ", edits[0], 1000.0 / sr
        if first:
            added, lag = sum(d for _, d in first if d > 0), sum(d for _, d in first)
            line += (
                f"{sum(d > 0 for _, d in first)} stretches +{added * ms:.1f} ms, "
                f"{sum(d < 0 for _, d in first)} cuts -{(added - lag) * ms:.1f} ms, "
                f"lag {lag * ms:.2f} ms ({lag} samples) from {(first[-1][0] + max(-first[-1][1], 0)) * ms:.0f} ms, "
                f"edits {' '.join(f'{d * ms:+.2f}@{u * ms:.2f}' for u, d in first)}"
            )
        else:
            line += "no edit"
        ctx.log.append(line + (f" (row 0 of {len(edits)})" if len(edits) > 1 else ""))
        if not any(edits):
            return x
        return torch.stack([fit_length(_splice(row, e), x.shape[-1]) for row, e in zip(x, edits)])


class ClockDriftStage(Stage):
    """Sender/receiver clock mismatch, in parts per million.

    Free-running telecom clocks differ by tens of ppm. The drift is realised
    with a windowed-sinc fractional resampler (flat to 0.9 Nyquist), then the
    output is padded or trimmed back to the input length. Positive drift
    means the receiver plays slower (the signal ends later).
    """

    def __init__(self, ppm=(-50.0, 50.0), name=None):
        super().__init__(name=name or "ClockDrift")
        self.ppm_range = resolve_range(ppm)

    def process(self, x: torch.Tensor, ctx: SimContext) -> torch.Tensor:
        ppm = ctx.uniform(*self.ppm_range)
        if abs(ppm) < 0.5:
            ctx.log.append(f"{self.name}: {ppm:+.0f} ppm")
            return x
        b, c, t = x.shape
        ratio = 1.0 + ppm * 1e-6
        new_len = int(round(t * ratio))
        half = 16
        taps = torch.arange(-half + 1, half + 1, device=x.device, dtype=x.dtype)   # [32]
        xf = x.reshape(b * c, t)
        y = torch.empty(b * c, new_len, device=x.device, dtype=x.dtype)
        # Fractional delay by windowed-sinc interpolation at the new grid, one
        # block of output samples at a time; each sample sees the same kernel
        # and neighbours whatever the block boundaries.
        for s in range(0, new_len, _BLOCK):
            e = min(s + _BLOCK, new_len)
            # Input positions in float64 on the CPU, which every device can
            # take: accurate to about 1e-7 samples up to 10^9 samples.
            pos = torch.arange(s, e, dtype=torch.float64) / ratio
            base = torch.floor(pos)
            frac = (pos - base).to(device=x.device, dtype=x.dtype)
            base = base.long().to(x.device)
            arg = taps.unsqueeze(0) - frac.unsqueeze(1)                              # [block, 32]
            sinc = torch.where(arg == 0, torch.ones_like(arg), torch.sin(math.pi * arg) / (math.pi * arg))
            win = 0.5 * (1.0 + torch.cos(math.pi * arg / half))
            k = sinc * win * (arg.abs() < half).to(x.dtype)
            k = k / k.sum(1, keepdim=True)
            idx = (base.unsqueeze(1) + taps.long().unsqueeze(0)).clamp(0, t - 1)      # [block, 32]
            y[:, s:e] = (xf[:, idx] * k.unsqueeze(0)).sum(-1)
        y = y[:, :t] if new_len >= t else F.pad(y, (0, t - new_len))
        ctx.log.append(f"{self.name}: {ppm:+.0f} ppm")
        return y.reshape(b, c, t)
