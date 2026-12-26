# phonesim

A provider-free phone-call audio-degradation simulator: a local, seeded model
of the signal path of a telephone call, running the real telephony codecs.

`phonesim` recreates, locally and with no third-party telephony services (no
Twilio / Telnyx / Vonage), the chain of distortions a signal accumulates when it
travels through a real phone call: VoIP/WebRTC transport, PSTN and cellular
interconnects, mobile voice codecs, packet loss, jitter, automatic gain control,
level control, background noise, and clock drift. **The codecs are real**:
G.722, G.726 and (with an AMR-capable ffmpeg build) AMR-NB and AMR-WB run
through ffmpeg, Opus through ffmpeg or the libopus library; G.711 companding is
the ITU-T segmented coder, in-process.
No codec is approximated: a profile whose codec this machine cannot run fails
when built, with the install hint.

Input defaults to **24 kHz** and output to the input rate; both rates are
parameters. Batches (`[B, T]`) can be processed as one call or, with
`per_example=True`, as one independent call per row, which is the mode for
data generation.

---

## Why this exists

A phone call band-limits the signal to a few kHz, compresses it with a lossy
speech codec (often more than once when the call crosses network boundaries),
chops it into packets that can be lost or delayed, re-levels it, and re-digitises
it at the far end. Any audio system that has to work over calls (speech
recognition, speaker verification, watermark detection, enhancement) needs to be
measured and trained against that channel.

Doing so with real calls means a telephony provider, cost and no
reproducibility. `phonesim` is a local, seeded model of the same signal path,
so you can measure over representative paths, generate degraded data at scale,
and reproduce a result from a seed.

---

## What it does and does not claim to do

**It models** the *signal-level* transformations of a call path: resampling,
the channel's band edges, real codec encode/decode, frame erasures with
receiver-side concealment, playout-buffer behaviour, send-side level control, ambient
noise, multi-transcode chains, and clock drift.

**Every codec is real.** A stock ffmpeg covers G.711, G.722, G.726 and Opus; an
**AMR-capable ffmpeg build** (libopencore-amr + libvo-amrwbenc) adds the real
**AMR-NB and AMR-WB** cellular codecs, the ones that carry mobile voice. AMR
and Opus are decoded with `libopencore_amrnb` / `libopencore_amrwb` / `libopus`
rather than ffmpeg's own decoders, and the run log records the ffmpeg version,
decoder and mode that ran. There is no approximation to fall back to: building
a profile whose codec is missing raises `CodecUnavailableError`. EVS has no
open encoder and ffmpeg has no G.729 encoder, so neither is offered.

---

## Installation

```bash
pip install phonesim        # core: numpy, torch, soundfile

# or from the repo root:
pip install -e .            # core
pip install -e ".[full]"    # + pyyaml, matplotlib, pesq, pystoi, pytest

# most profiles need ffmpeg on the PATH:
#   apt-get install ffmpeg   (or: brew install ffmpeg)
# the default profile also needs the AMR encoders and libopus (both below)
```

This installs the package (so `import phonesim` works from anywhere) and a
`phonesim` console command. For GPU use, install the torch build matching your
CUDA version from <https://pytorch.org>. Quick check:

```python
import phonesim
print(phonesim.list_profiles())
```

### Real codecs via ffmpeg

`phonesim` probes which codecs the ffmpeg on `PATH` (or the one named by
`PHONESIM_FFMPEG`) can round-trip:

```python
from phonesim import ffmpeg_backend
print(sorted(ffmpeg_backend.available_codecs()))
# stock ffmpeg → ['g711_alaw', 'g711_ulaw', 'g722', 'g726', 'opus']
# AMR-capable  → … plus 'amr_nb' and 'amr_wb'
```

A **stock distro ffmpeg cannot run AMR**: it has neither the encoders
(`libopencore-amrnb`, `libvo-amrwbenc`) nor the OpenCORE decoders.
`tools/build_ffmpeg.sh` builds an ffmpeg that has them, on Linux and macOS.
It needs curl, patch, a C and C++ toolchain, make, pkg-config and the libopus
development files (`apt-get install build-essential curl pkg-config
libopus-dev`, `brew install pkgconf opus`):

```bash
tools/build_ffmpeg.sh ~/.local/phonesim-ffmpeg     # from the repo root
export PHONESIM_FFMPEG=~/.local/phonesim-ffmpeg/bin/ffmpeg
```

It builds opencore-amr 0.1.6, vo-amrwbenc 0.1.3 and ffmpeg 7.0.2 from their
releases, ffmpeg with only what phonesim calls, and patches opencore-amr's
AMR-WB decoder (`tools/opencore-amr-gain-history.patch`), which through 0.1.6
mutes lost frames instead of fading them: on speech at −26 dBov and
12.65 kbit/s, three lost frames in a row come out 11, 44 and 52 dB below the
loss-free decode in the median, and 2, 7 and 14 dB below with the patch, the
levels of the 3GPP reference decoder (TS 26.173).

The no-compile path on Linux is a static GPL build:

```bash
base=https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
curl -fL -o ffmpeg-release-amd64-static.tar.xz "$base"
curl -fL -o ffmpeg-release-amd64-static.tar.xz.md5 "$base.md5"
md5sum -c ffmpeg-release-amd64-static.tar.xz.md5
tar xf ffmpeg-release-amd64-static.tar.xz
install ffmpeg-*-amd64-static/ffmpeg ~/.local/bin/ffmpeg     # ~/.local/bin on PATH

ffmpeg -hide_banner -encoders | grep -i amr
#  A....D libopencore_amrnb   OpenCORE AMR-NB ... (codec amr_nb)
#  A....D libvo_amrwbenc      Android VisualOn AMR-WB ... (codec amr_wb)
```

Its 7.0.2 build carries opencore-amr 0.1.3, without the patch; on speech at
−26 dBov without lost frames that version's AMR-WB decoder also differs from
the reference decoder, by 12 to 17 dB below the signal across the nine modes
and by 12 dB at 12.65 kbit/s, where 0.1.6 matches it sample for sample.

Licensing: phonesim is MIT and links nothing at build time; it calls the `ffmpeg`
binary at runtime. The AMR libraries (opencore-amr, vo-amrwbenc) are
Apache-2.0, and the script's opencore-amr is a modified version (the patch);
ffmpeg accepts them only with `--enable-version3`, which makes the ffmpeg
build LGPLv3 (the script's build), or GPLv3 when `--enable-gpl` is also set
(the static build sets both). Distributing such a binary together with your
software carries those licences' obligations; the AMR codecs are also subject
to patents in some jurisdictions.

Without AMR, the `voip_to_cellular_*`, `trunk_to_cellular_narrowband` and
`stress_multi_transcode` profiles raise `CodecUnavailableError` when built; the
PSTN and G.722 profiles work with a stock ffmpeg (`pstn_narrowband` and
`trunk_g711_narrowband` need none), the two `voip_opus_*` profiles need
libopus and no ffmpeg (next section).

### Opus erasures need libopus

Erasing Opus frames runs Opus in-process through the libopus shared library
(`apt-get install libopus0`, `brew install opus`; system and Homebrew paths are
searched, `PHONESIM_LIBOPUS` names any other file), so the decoder's own
concealment and in-band FEC apply; `voip_opus_fullband` runs Opus there in
every `network` condition, also in `clean`, where nothing is erased. Without
it, the two `voip_opus_*` and the two `voip_to_cellular_*` profiles raise
`CodecUnavailableError`.

> **Device support:** CPU and NVIDIA CUDA; torch tensors are processed on the
> device they arrive on. ffmpeg and libopus always run on the CPU; the
> in-process G.711 coder runs on the tensor's device.

---

## Quick start

### Degrade an audio file

```python
from phonesim import PhoneCallSimulator, load_audio, save_audio

x, sr = load_audio("input.wav", sr=24000)               # loads & resamples to 24 kHz
sim = PhoneCallSimulator(profile="voip_to_cellular_narrowband")
y = sim(x, seed=1234)                                   # reproducible degraded audio
save_audio("degraded.wav", y, sr=24000)
```

`sim(x)` accepts and returns a NumPy array **or** a torch tensor, of rank
`[T]`, `[B, T]`, or `[B, C, T]`, and gives back the same type and rank at the
output rate (24 kHz here).
`sim(x, seed=1234, per_example=True)` gives each row of a batch its own call.

### Other sample rates

An array carries no sample rate, so each call states it: `input_sample_rate`
is the rate `x` is at, `output_sample_rate` the rate `y` comes back at (the
input rate unless set), and `save_audio` writes the `sr` it is given into the
file header. To keep a file's own rate:

```python
x, sr = load_audio("input.wav", sr=None)                # the file's rate, e.g. 44100
sim = PhoneCallSimulator(input_sample_rate=sr)          # output at the same rate
y = sim(x, seed=1234)
save_audio("degraded.wav", y, sr=sim.output_sample_rate)
```

Each profile resamples to 8, 16 or 48 kHz on entry and to the output rate on
exit, through the same low-pass at any pair of rates, so a 44.1 kHz caller gets
the channel a 24 or 48 kHz caller gets (`voip_opus_fullband` passes what the
caller's rate holds: up to 11.8 kHz at 24 kHz, 20 kHz at 44.1 or 48 kHz).
`save_audio` requires `sr`, and
`analyze_channel` / `plot_channel` require `sample_rate`: a call without the
rate raises `TypeError`.

---


## The built-in profiles

A *profile* is a named combination of stages modelling one call path. All
start at the input rate (24 kHz by default) and end at the output rate (the
input rate unless set).

Profiles are versioned: `name` resolves to the latest version, `name@N` pins
version `N`. A version fixes the stage chain and its parameters; a change to
either ships as a new version. The codec implementation and the arithmetic
inside a stage are not part of the version: the ffmpeg or libopus build and
the decoder that ran are recorded in the run log, a release that corrects a
stage's arithmetic states in the changelog how much the output changes, and
output is reproducible for a given phonesim release, seed, version and codec
build on one machine and torch thread count. `phonesim info` lists the versions.

| Profile | Models | Internal rate | Path |
|---|---|---|---|
| `pstn_narrowband` | Analogue loop into a G.711 exchange | 8 kHz | send-side level + ambient noise, ~300 Hz low edge, roll-off from 3.4 kHz to 4 kHz, G.711 (µ-law, or A-law with `law="alaw"`), clock drift |
| `pstn_g726` | PSTN over G.726 ADPCM | 8 kHz | as above with G.726 (32 kbit/s) |
| `trunk_g711_narrowband` | Digital entry on a G.711 trunk, captured on the trunk | 8 kHz | start offset of 0–20 ms, G.711 (µ-law, or A-law with `law="alaw"`); no send-side level or ambient noise, band-edge stage, erasures, playout buffer or clock drift |
| `trunk_to_cellular_narrowband` | Digital entry on a G.711 trunk into a mobile call | 8 kHz (16 kHz with `codec="amr_wb"`) | start offset of 0–20 ms, G.711 → roll-off from 3.4 kHz to 4 kHz, no low edge → AMR-NB, or AMR-WB carrying the narrowband audio, with radio erasures, adaptive playout, clock drift within ±5 ppm; `network` sets erasures and playout, `bitrate` the AMR mode, `law` the G.711 law |
| `voip_opus_fullband` | Digital entry into an Internet call, Opus on a 48 kHz clock | 48 kHz | start offset of 0–20 ms, Opus (libopus) at 32 kbit/s with erasures (FEC + PLC), playout buffer, clock drift within ±5 ppm; no send-side level or ambient noise, no band-edge stage; `network` sets erasures and playout, `bitrate` the Opus rate, `stream_start` adds the receiver's edits at the start of a stream |
| `voip_opus_wideband` | WebRTC / VoIP | 16 kHz | send-side level + ambient noise, ~50–80 Hz low edge, roll-off from ~7 kHz, Opus (libopus) with erasures up to 5 % (FEC + PLC), adaptive playout, clock drift |
| `voip_g722_wideband` | SIP HD voice over G.722 | 16 kHz | send-side level + ambient noise, ~50–80 Hz low edge, roll-off from ~7 kHz, G.722 with erasures up to 1 % (G.711 App. I PLC), adaptive playout, clock drift |
| `voip_to_cellular_wideband` | VoIP into mobile **HD** voice | 16 kHz | send-side level + ambient noise, Opus hop with erasures up to 1 % → wideband edges → AMR-WB with radio erasures up to 1 %, optional AMR-NB second transcode, adaptive playout, clock drift |
| `voip_to_cellular_narrowband` | VoIP into a **regular (non-HD)** mobile call | 8 kHz | send-side level + ambient noise, Opus hop with erasures up to 1 % → 8 kHz, ~100 Hz low edge, roll-off from 3.4 kHz to 4 kHz → AMR-NB with radio erasures up to 1 %, adaptive playout, clock drift; `bitrate` selects the AMR-NB mode |
| `stress_multi_transcode` | Synthetic stress chain (not a real route) | 16/8/16 kHz | brick-wall band-pass, Opus → packet loss → AMR-NB → G.711 → packet loss → AMR-WB, jitter buffer, AGC, noise, clipping, speed drift, time offset |

Six profiles share one structure: the two `pstn_*`, `voip_opus_wideband`,
`voip_g722_wideband` and the two `voip_to_cellular_*`. On the send side the
active speech level is set and ambient noise added before the first encoder,
as a handset or platform does. Band edges are the ones the codec and handset
define: a 2nd-order low edge (250–320 Hz on the analogue loop, ~100 Hz on
the digital narrowband path, 50–80 Hz on the wideband ones) and a roll-off
from the codec's passband to the channel Nyquist. The four packetised
profiles among these six erase frames and conceal them on the receiving
side. AMR and Opus frames are removed from the coded stream before the
decoder: AMR runs its decoder's error concealment, which carries the error
into the following frames; libopus decodes the frame from the next packet's
in-band FEC when it carries one, which none does in the first 5 s of a call,
and otherwise runs its PLC. G.722 is decoded in full and the
erased frames are replaced in the decoded PCM by the ITU-T G.711 Appendix I
waveform substitution (`phonesim.plc`), scaled to 16 kHz. Network loss and
late arrivals are one erasure process per hop, in bursts: up to 1 % of frames
on a managed trunk or a radio leg (the LTE conversational-voice loss target),
up to 5 % on the public Internet (`voip_opus_wideband`). The playout buffer
adapts by expanding or dropping single frames; clock drift is within ±50 ppm.
`stress_multi_transcode` instead uses brick-wall band-passes, packet loss and
a jitter buffer in the decoded signal, AGC, added noise, clipping, speed drift
and a start offset.

The two `trunk_*` profiles and `voip_opus_fullband` have a digital entry: the
audio enters the network as samples, with no room noise, level control or
handset filter, so the input's level is the level in the network (G.711 and the
Opus stage clip an input above full scale, and a resample after them can
overshoot full scale). A start offset
drawn per call puts the start of the audio anywhere in the first 20 ms frame.
`trunk_g711_narrowband` is captured on the trunk: no erasures, no playout
buffer, no clock drift.

`trunk_to_cellular_narrowband` follows the audio from that trunk, which erases
nothing, into a mobile call and captures it after the handset's decoder and
playout buffer. `network` names the condition of the radio leg: it sets the
`erasure_rate` and `burst_probability` of the AMR stage and the `adapt_rate` of
the playout buffer, each rate drawn per call inside its range, and never the
stage chain (`profile_params={"network": "fair"}`).

| `network` | `erasure_rate` (share of frames) | `burst_probability` | playout `adapt_rate` (share of frames), `trunk_to_cellular_narrowband` | playout `adapt_rate`, `voip_opus_fullband` |
|---|---|---|---|---|
| `clean` | 0 | – | 0 | 0 |
| `good` (default) | 0–0.1 % | 0.3 | 0–0.3 % | 0 |
| `fair` | 0.1–1 % | 0.3 | 0–0.3 % | 0–0.3 % |
| `poor` | 1–10 % | 0.5 | 0–0.3 % | 0–0.3 % |

`voip_opus_fullband` is captured after the receiver's decoder and playout
buffer of an Internet call, with Opus on libopus in every condition. `network`
names the condition of the hop to the receiver: the erasure columns of the
table, and a playout buffer that adapts in `fair` and `poor` only. The encoder
is told the erasure rate drawn for the call 5 s in, rounded to a whole percent,
so no `clean` or `good` call carries in-band FEC, and a `fair` call only when
it drew 0.5 % or more. With `bitrate` below 32 kbit/s libopus can add less of
it, or none.

`profile_params={"stream_start": True}` says that the input starts where the
stream starts and adds `PlayoutStartStage` after the decoder: the start-up of a
receiver that plays the first packet at once and builds its buffer while the
call runs, with the constants of NetEq, the jitter buffer in the WebRTC source
(`modules/audio_coding/neteq`). For the first 0.56 s it repeats single pitch
periods (2.5 to 14.9 ms, cross-faded, at most one per 60 ms) while the output
lags by less than 70 ms, then cuts periods while the lag is 30 ms or more. On 109
stream starts of synthetic speech (3 s each, median level −18 dBFS, 48 kHz in
and out, seeds 0–4, `good`, libopus 1.6.1) it repeats 8 periods (+67 ms), cuts
5 (−42 ms) and leaves the audio 26 ms late, without that much of its end
(medians; trimmed to 0.5 s, the clips end before the first cut and keep 62 ms);
the last edit is over 0.8 s in (median; 1.52 s at the latest), and the run log
lists every edit (those of the first row when a batch runs as one call). With
one second of digital silence before 10 s of speech, every edit was in the
silence (24 kHz in and out, seeds 0–199); with a noise floor at −65 dBFS
instead, a cut reached the first word in 2 of 200 calls.

Use `phonesim.list_profiles()` to enumerate profiles and
`PhoneCallSimulator(profile=...).describe()` to print the exact stage chain with
the backend and mode of each codec.

**Wideband vs narrowband cellular.** `voip_to_cellular_wideband` models an **HD
voice** call (AMR-WB, ~7 kHz), which the model assumes is negotiated along the
whole path. `voip_to_cellular_narrowband` models a call delivered **narrowband**
(AMR-NB, ~3.4 kHz), the assumption for a call that does not negotiate HD end to
end. Its `bitrate` argument selects the AMR-NB mode (`12.2k`, the default, down
to `4.75k`); lower modes model poorer radio conditions, e.g.
`profile_params={"bitrate": "7.4k"}`.

---

## The signal path, stage by stage

The package is built from small `Stage` modules (each an `nn.Module`) composed
into a `Pipeline`. The stages, grouped by what they model:

- **Rate & bandwidth**: `ResampleStage` (polyphase resampling
  between rates), `ChannelEdgeStage` (2nd-order low edge plus a roll-off to the
  channel Nyquist; the edges of a digital channel), `BandlimitStage` (brick-wall
  FIR band-pass; `stress_multi_transcode` and custom chains).
- **Send side**: `AmbientNoiseStage` (room noise at an SNR relative to the active
  speech level, entering before the encoder), `SpeechLevelStage` (P.56-style
  active speech level), `LimiterStage` (peak limiter, identity below the knee).
- **Codecs**: `CodecStage`, three backends: `ffmpeg` (G.711/G.722/G.726/Opus,
  plus AMR-NB/AMR-WB when built in; AMR and Opus through the OpenCORE and
  libopus decoders, delay-compensated), `native` (G.711 via `CompandingStage`,
  the exact segmented coder; the default for G.711, used by `pstn_narrowband`,
  the two `trunk_*` profiles and the G.711 hop of `stress_multi_transcode`,
  while `pstn_g726` runs G.726
  through `ffmpeg`) and `libopus` (Opus in-process). `erasure_rate` erases
  20 ms frames in bursts. AMR and Opus frames are removed from the coded
  stream before the decoder (AMR: the slot becomes a NO_DATA frame and the
  decoder runs its error concealment, which carries the error into the
  following frames; Opus: libopus decodes from the next packet's in-band FEC
  when it carries one, which none does in the first 5 s, otherwise runs its
  PLC). G.711, G.722 and G.726 are decoded in full and the erased frames are
  replaced in the decoded PCM by the ITU-T G.711 Appendix I waveform
  substitution (`phonesim.plc`).
- **Packetization / transport**: `PlayoutBufferStage` (per-frame under/over-run
  with overlap-add; bursty late arrivals concealed), `PacketLossStage` (bursty
  loss with repeat-and-fade in the decoded signal), `JitterBufferStage` (late
  frames and under-runs in the decoded signal); the packetised profiles erase
  frames in `CodecStage` and use `PlayoutBufferStage`, `stress_multi_transcode`
  and custom chains use the other two. `PlayoutStartStage` (the start of a
  stream at a receiver that time-scales speech: single pitch periods repeated,
  then cut) is the `stream_start` option of `voip_opus_fullband`.
- **Level & nonlinearity**: `AGCStage`, `GainStage`, `ClipStage`.
- **Noise**: `NoiseStage` (white / pink / mains-hum at a target SNR).
- **Timing**: `ClockDriftStage` (clock mismatch in ppm, windowed-sinc
  fractional resampling), `SpeedDriftStage` (drift as a linear-interpolation
  resample), `TimeOffsetStage` (recording start offset).

A final resample returns the signal to the output rate (the input rate unless
set) regardless of the internal path.

---

## Signal analysis

`phonesim.analyze_channel(clean, degraded, sample_rate, metrics=None)`
returns a dictionary of metrics: alignment-corrected SNR, per-band
energy ratios, high-frequency energy above 4 kHz / 8 kHz, PESQ and STOI (if those
packages are installed), and, if you pass `metrics={name: fn}` with
`fn(audio, sr) -> float`, each of your own task metrics on clean vs degraded
audio.

`phonesim.plot_channel(clean, degraded, sample_rate, path="channel_analysis.png")`
renders a side-by-side comparison (waveforms, spectrograms, log-mel, frequency
response and band energy) to a PNG. `sample_rate` is the rate both signals
are at; both functions require it.

```python
from phonesim import analyze_channel
report = analyze_channel(clean, degraded, sample_rate=24000,
                         metrics={"my_score": my_metric})
print(report["snr_db"], report["my_score_clean"], report["my_score_degraded"])
```

---

## Command-line interface

```bash
python -m phonesim.cli info                              # list profiles & available codecs
python -m phonesim.cli run  --in a.wav --out b.wav --profile pstn_narrowband --seed 7
python -m phonesim.cli analyze --clean a.wav --degraded b.wav --plot out.png --json metrics.json
python -m phonesim.cli batch --in-dir clips/ --out-dir degraded/ --profile voip_opus_wideband
```

`run` and `batch` build the pipeline from `--profile` (default
`voip_to_cellular_narrowband`) or from `--config config.yaml`, which replaces
`--profile`: the file names a profile (`profile: voip_opus_fullband`, its
parameters under `params: {network: fair}`) or lists the stages itself. With
`--config` the file's `input_sr` / `output_sr` set the rates and `--sr` /
`--out-sr` may only repeat them; a different value exits with status 2.
Without `--config`, `--sr` / `--out-sr` set the rates. The input rate defaults
to 24000 and the output rate to the input rate.
`--deterministic` (`randomize=False`) fixes each parameter at the midpoint of
its range. Frame erasures, playout adaptations and noise are still drawn from
the seed (0 without `--seed`), so a run repeats but can still have them. A
`--config` stage list with the rates at 0 has no erasures or adaptations, nor
has a profile with `network: clean` in its `params`.
`analyze --plot` needs `pip install "phonesim[plot]"`, a YAML `--config`
`pip install "phonesim[yaml]"` (a JSON one needs neither).

---

## Configuration files

Pipelines can be described in YAML/JSON instead of code, either by naming a
profile or by listing stages explicitly:

```yaml
input_sr: 24000
output_sr: 24000
stages:
  - {type: ResampleStage, from_sr: 24000, to_sr: 16000}
  - {type: BandlimitStage, low_hz: 50, high_hz: 7000}
  - {type: CodecStage, codec: amr_wb, bitrate: 12.65k}
  - {type: PacketLossStage, loss_rate: 0.02, burst_probability: 0.2}
  - {type: NoiseStage, snr_db: [25, 40]}
  - {type: ResampleStage, from_sr: 16000, to_sr: 24000}
```

```python
sim = PhoneCallSimulator.from_config("config.yaml")
```

`input_sr` and `output_sr` are optional: `input_sr` defaults to 24000 and
`output_sr` to `input_sr`. A
`ResampleStage`'s `from_sr` is the rate the signal should reach it at: the
`input_sr`, or the previous resample's `to_sr`. A signal at another rate
raises `ValueError` when the pipeline runs. Without `from_sr` the stage takes
any rate.

---

## Reproducibility

Every call takes an optional `seed`. The simulator seeds a dedicated
`torch.Generator`, so the same input, seed, phonesim release, profile version
and codec build (ffmpeg, libopus) yield identical output on one machine and
torch thread count.
A seed gives the same call conditions (level, band edges, erasure rates,
drift) at any clip length and batch size. Each stage draws from its own
generator, seeded from the call's seed, the stage's class and its count
among the stages of that class in the chain (the first `CodecStage`, the
second, …). Two profiles draw the same random numbers in the stages they
share, so from one seed `pstn_narrowband` and `pstn_g726`,
`voip_opus_wideband` and `voip_g722_wideband`, and
`voip_to_cellular_narrowband` and `voip_to_cellular_wideband` draw each
per-call parameter at the same point of its range.
Across machines the G.711 path reproduces to better than 60 dB SNR (the test
suite pins its output); the adaptive coders (G.726, G.722, Opus, AMR) turn
last-bit differences in their input into different bitstreams. The run log
has one line per stage (none for a resample between equal rates) with the
parameters drawn and, for each codec, the build, decoder and mode:

```python
y, log = sim(x, seed=1234, return_log=True)
```

With `per_example=True`, row 0 of a batch uses `seed` and the other rows use
seeds drawn from a generator seeded with it (`phonesim.simulator.row_seeds`).

---

## Shapes at a glance

- **Internal tensor convention**: `[B, C, T]`. The public API accepts `[T]`,
  `[B, T]`, `[B, C, T]`, NumPy or torch, and restores the original rank/type.
- **Output rate**: always `output_sample_rate` (the input rate unless set).

---

## Project layout

```
phonesim/
  phonesim/
    core.py           # Stage / Pipeline / SimContext, shape & dtype handling
    dsp.py            # resampling, FIR filters, level helpers
    ffmpeg_backend.py # codec round-trips through ffmpeg (G.711/G.722/G.726/Opus + AMR-NB/WB if built in)
    opus_backend.py   # Opus through the libopus shared library (PLC, in-band FEC)
    plc.py            # ITU-T G.711 Appendix I packet loss concealment
    stages/           # all signal-path stages
    profiles/         # named profiles + registry
    simulator.py      # PhoneCallSimulator / PhoneCallPipeline
    analysis.py       # metrics + plotting
    config.py         # YAML/JSON pipeline loading
    io_utils.py       # load_audio / save_audio
    cli.py            # command-line interface
  tests/              # pytest suite
  examples/           # runnable scripts
  tools/              # build_ffmpeg.sh and the opencore-amr patch it applies
  pyproject.toml      # packaging / install / console script
  README.md           # this documentation
```

## Effective bandwidth per profile

Share of the *output* energy per band, and the −3 dB band relative to 1 kHz,
for a 5 s white-noise probe through each profile (24 kHz in/out, deterministic
parameters, 4096-point Welch spectra):

| Profile | 0–4 kHz | 4–8 kHz | 8–12 kHz | −3 dB band |
|---|---|---|---|---|
| `pstn_narrowband` | 1.00 | ~0 | ~0 | ~300 Hz – 3.4 kHz |
| `pstn_g726` | 1.00 | ~0 | ~0 | ~300 Hz – 3.4 kHz |
| `trunk_g711_narrowband` | 1.00 | ~0 | ~0 | 0 Hz – 3.9 kHz |
| `trunk_to_cellular_narrowband` | 1.00 | ~0 | ~0 | ~100 Hz – 3.4 kHz² |
| `voip_to_cellular_narrowband` | 1.00 | ~0 | ~0 | ~120 Hz – 3.3 kHz, roll-off to 4 kHz |
| `stress_multi_transcode` | 1.00 | ~0 | ~0 | ~350 Hz – 3 kHz |
| `voip_to_cellular_wideband` | 0.69 | 0.31 | ~0 | ~80 Hz – 6 kHz¹ |
| `voip_opus_wideband` | 0.65 | 0.35 | ~0 | ~80 Hz – 6.9 kHz |
| `voip_g722_wideband` | 0.59 | 0.41 | ~0 | ~70 Hz – 7 kHz |
| `voip_opus_fullband` | 0.31 | 0.19 | 0.49 | ~60 Hz – 11.8 kHz³ |

¹ AMR-WB at 12.65 kbit/s; `profile_params={"second_transcode": True}` adds an
AMR-NB interconnect hop that collapses the call to the narrowband path.

² With AMR-NB, the default; with `codec="amr_wb"` this probe reads
~40 Hz – 2.9 kHz.

³ At the default 32 kbit/s, where Opus codes in hybrid mode and the probe comes
out about 3 dB down between 5.5 and 7.8 kHz and 4 to 5 dB down from there to
8 kHz; with `bitrate="96k"` it codes CELT-only while the encoder is told no
loss, flat there, and the shares are 0.34, 0.34 and 0.32. The upper edge is
that of the 24 kHz caller: at 48 kHz in and out the band reaches 20 kHz.

If a downstream system depends on fine spectral detail above 3.4 kHz, only the
wideband profiles and `voip_opus_fullband` keep it (`trunk_g711_narrowband`
keeps it up to 3.9 kHz); the
mobile narrowband path, the common case for a call to an ordinary number, keeps
the telephone band only.

## Assumptions and limitations

- **No EVS, no G.729.** EVS has no open encoder and ffmpeg has no G.729 encoder
  (an open one exists outside ffmpeg), so neither is offered; VoLTE with EVS is
  not modelled.
- **G.722 and G.726 conceal with the G.711 Appendix I algorithm**, scaled to the
  codec's rate; G.722's own Appendix III/IV PLC is not implemented. AMR and Opus
  conceal with their own decoders.
- **Unpatched, opencore-amr mutes lost AMR-WB frames.** Its AMR-WB decoder
  (through 0.1.6) does not shift its history of past gains, so a lost frame
  is decoded with zero gains. Of consecutive lost frames of a steady voiced
  signal at 12.65 kbit/s it returns the first three 14, 50 and 58 dB below the
  loss-free decode, where the 3GPP reference decoder (TS 26.173) and the build
  of `tools/build_ffmpeg.sh`, which patches opencore-amr, return them 2, 5 and
  10 dB below. This is what the radio erasures of `voip_to_cellular_wideband`,
  and of `trunk_to_cellular_narrowband` with `codec="amr_wb"`, get on a build
  without the patch, such as the static one:
  `ffmpeg_backend.conceals_erasures("amr_wb")` is false, the run log reads
  `decoder mutes lost frames` and `phonesim info` names the codec. AMR-NB
  frames are concealed (1, 3 and 10 dB below).
- **G.711, G.722 and G.726 decoder state is never disturbed by an erasure.**
  These codecs are decoded in full and the erased frames are replaced in the
  decoded PCM, so the post-erasure divergence a real ADPCM receiver (G.722,
  G.726) shows is not modelled; from 10 ms after an erasure, once the
  concealment has faded out, the decoded PCM equals a loss-free decode.
- **`native` and `ffmpeg` G.711 are not bit-identical.** Same decoder; ffmpeg's
  encoder table rounds differently at the decision levels, so 512 µ-law and 964
  A-law of the 65536 int16 inputs take the adjacent code, one level apart.
- **Transport effects are statistical, not protocol-accurate.** Erasures follow
  a two-state (Gilbert-Elliott) chain per codec hop; jitter-buffer adaptation
  and level control are parametric models, not RTP/WebRTC implementations.
  `PlayoutStartStage` is a model of one receiver family (NetEq) on a path
  without jitter, not a measurement of real calls, and it does not stand for
  the receiver of a phone: the mobile profiles do not take the option.
- **The trunk capture has no loss, and its output lags the input.**
  `trunk_g711_narrowband` erases no frame: an endpoint that records the frames
  it receives one after the other cuts a lost frame out of the recording and
  shortens it, which no stage does. The output lags the input by the start
  offset (0 to 20 ms, in the run log) and loses the last 0 to 20 ms of the
  input. Its band ends at the edge of the 8 kHz resampler (−3 dB at 3.9 kHz;
  at 8 kHz in and out nothing is resampled and the band reaches 4 kHz);
  no narrower entry filter is modelled. The outputs of
  `trunk_to_cellular_narrowband` and `voip_opus_fullband` have the same lag
  and lose the same tail, plus one 20 ms frame from each expansion of the
  playout buffer to the next drop (both in the run log; none in `clean`, nor
  in `good` of `voip_opus_fullband`) and, with `stream_start`, the lag its
  edits leave (in the run log). `voip_opus_fullband` also ends in up to
  6.5 ms of silence, the Opus look-ahead, and `trunk_to_cellular_narrowband`
  with `codec="amr_wb"` in up to 5.9 ms, the AMR-WB delay: all of it when the
  clip is a whole number of 20 ms frames and no lag of the playout buffer or
  of `stream_start` is left at its end.
- **No acoustic path is modeled.** Room reverberation, speaker/handset
  acoustics, acoustic echo, and the receiver's re-recording/re-digitization step
  are out of scope; add them before or after the simulator if needed.

## Checking a profile against your own path

Each profile but `stress_multi_transcode` is a physically motivated model of
its path; no comparison against recorded calls ships with this release. To
check a profile against your own path, record the same clips through a real
call, run `analyze_channel(clean, received, sample_rate=sr)` on both the real and the simulated
output, and compare the distributions. Prefer changing a parameter for a physical
reason over tuning it to a handful of recordings.

## Further reading

- `examples/degrade.py` — degrade a WAV (or a synthetic tone) through a
  profile and print channel metrics.
- `examples/network_conditions.py` — one clip through `voip_opus_fullband`
  or `trunk_to_cellular_narrowband` under each `network` condition, with
  the run log of each call.
- `examples/batch.py` — a batch as independent calls with
  `per_example=True`: each row's run log, and the same batch again from
  the same seed.
- `examples/voip_opus_fullband_fair.yaml` — a profile and its parameters
  for `phonesim run --config`.
- `tests/test_phonesim.py` — executable specification: output rate, shape/type
  preservation, determinism, length preservation, band-limiting behaviour, the
  physics of most stages and batch processing are asserted there and double as
  usage examples; `tests/test_timing.py` holds drift and `PlayoutStartStage`,
  `tests/test_resample.py` the resampler.
- Each stage and the high-level classes carry docstrings; e.g.
  `help(phonesim.PhoneCallSimulator)`.
