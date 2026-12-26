# Changelog

## Unreleased

### Fixed

- A seed gives the same call conditions at any clip length and batch size.
  0.2.0 drew everything in turn from one generator, the noise per sample: with
  seed 1234, `pstn_narrowband` drew a level target of −24.9 dBov and a clock
  drift of −23 ppm on 240000 samples at 24 kHz, and −29.1 dBov and +10 ppm on
  239999; now −31.2 dBov and +45 ppm on both. Each stage draws from its own
  generator, seeded from its class, its count among the stages of that class
  and the call's seed, so one seed gives two profiles the same random numbers
  in the stages they share. `PlayoutBufferStage` and `JitterBufferStage` draw
  both rates first, also outside a pipeline. The seeded output of every profile
  changes, as does a deterministic run without a seed (it uses seed 0): on two
  10 s clips of 24 kHz speech, seeds 0–9, the difference from 0.2.0 is −13 to
  +8 dB re the output in randomized runs, and −35 to −21 dB (PSTN profiles) or
  −22 to +3 dB (others) in deterministic ones. A custom chain's draws change
  too; a run that draws none is unchanged. Profile versions are unchanged.
- An Opus hop on libopus tells its encoder a loss of exactly half a percent
  rounded up, as the `CodecStage` docstring says ("a rate below 0.5 % rounds
  to 0"). It rounded halves to even: 0.5 % was told as 0 % and 2.5 % as 2 %.
  A random draw does not land on a half; deterministic runs do. The two
  `voip_to_cellular_*` profiles are now told 1 % and differ from 5 s on, by
  18–21 dB below the output on two 10 s clips of speech at 24 kHz;
  `voip_opus_wideband` is told 3 %, with the same output on those clips.

### Changed

- An Opus hop on libopus tells its encoder the loss rate 5 s into the signal
  (`opus_backend.REPORT_S`), as the first receiver report tells a WebRTC
  sender; 0.2.0 told it before the first frame. Until then no packet carries
  an in-band FEC copy: frames erased in the first 5 s are concealed by PLC,
  and clips shorter than 5 s get no in-band FEC on an Opus hop. On 10 s of
  the test suite's speech-like signal at the settings of the 0.2.0 profiles
  (24 kbit/s, 16 kHz, 1 % or 5 % of the frames erased, libopus 1.6.1) FEC
  recovers 26 % of the erased frames, against 52 % in 0.2.0. By itself this
  changes output only where the encoder is told 1 % or more
  (`voip_opus_wideband`, the two `voip_to_cellular_*` profiles, a custom
  `CodecStage(backend="libopus")`): on 6 s of that signal (16 kHz in and
  out, seeds 0–9) the three profiles' runs told 1 % or more differ by
  6–15 dB below the output from the same runs told before the first frame,
  and those told 0 % not at all. Against 0.2.0 every seeded run also changes
  with its draws (Fixed, above). The run log reads
  `encoder told N % loss after 5 s`, or `encoder not told (clip of 5 s or
  less)`. `opus_backend.encode_decode` takes the time as `report_s` (0 tells
  the encoder before the first frame) and raises `ValueError` for an
  `expected_loss_pct` outside 0–100.
- The run log has one line per stage (none for a resample between equal
  rates), with the rates the stage drew. By itself this changes log text
  only, not the audio or the random draws:
  - `CodecStage` lines carry `erasure_rate`, and a native G.711 stage no
    longer writes a `Compand-…: G.711` line before its own;
  - `PlayoutBufferStage` lines carry `adapt_rate`, `JitterBufferStage` lines
    `underrun_rate` and the frame an under-run duplicated;
  - `LimiterStage` writes a line on every call and counts the samples above
    the knee, where it compresses, not those above the ceiling;
  - `SpeedDriftStage` and `PacketLossStage` write their line when they draw 0.

### Added

- `tools/build_ffmpeg.sh PREFIX` builds an AMR-capable ffmpeg on Linux and
  macOS from the opencore-amr 0.1.6, vo-amrwbenc 0.1.3 and ffmpeg 7.0.2
  releases, pinned by sha256: an LGPLv3 build with only the codecs and formats
  phonesim calls. CI's AMR leg uses it; the static build stays as the
  no-compile alternative. The two differ in AMR-WB output (measured on builds
  from source, speech at −26 dBov, 12.65 kbit/s):
  - The script applies `tools/opencore-amr-gain-history.patch`. Unpatched,
    the AMR-WB decoder of opencore-amr (through 0.1.6) mutes lost frames:
    three in a row are in the median 11, 44 and 52 dB below the loss-free
    decode; patched, 2, 7 and 14 dB below, the levels of the 3GPP reference
    decoder (TS 26.173). Of the built-in profiles only
    `voip_to_cellular_wideband` and `trunk_to_cellular_narrowband` with
    `codec="amr_wb"` erase AMR-WB frames.
  - opencore-amr 0.1.3, the version in the static build, does not read the
    last bits of each AMR-WB frame: without loss its output differs from the
    reference decoder's by 12 dB below the signal, where 0.1.6 matches it
    sample for sample.

  The script compiles the AMR libraries with `-fwrapv -fno-strict-aliasing`;
  without them Apple clang 21 builds an AMR-NB decoder that differs from its
  reference decoder (TS 26.073) in 2,433 samples of 13.7 min of speech.
- `ffmpeg_backend.conceals_erasures(codec)` probes whether this ffmpeg's AMR
  decoder conceals erased frames or mutes them, as opencore-amr's AMR-WB
  decoder does through 0.1.6 (README, Limitations). On such a build a codec
  stage with AMR-WB erasures logs `decoder mutes lost frames` where it logged
  `decoder concealment`, and `phonesim info` names the codec. The probe
  changes no output.
- Profile `trunk_g711_narrowband` models audio that enters the network as
  samples on a G.711 trunk, captured on the trunk. The chain is a start offset
  of 0 to 20 ms and G.711 (`law`) at 8 kHz, with no ambient noise, level
  control, limiter, band-edge stage, erasures, playout buffer or clock drift,
  so the input's level is the level in the network. At 24 kHz in and out the
  response is within 0.1 dB of its 1 kHz value from 100 Hz to 3.7 kHz and 3 dB
  down at 3.90 kHz (60 s of white noise at −26 dBFS, deterministic parameters).
- Profile `trunk_to_cellular_narrowband` follows the audio of
  `trunk_g711_narrowband` into a mobile call: the narrowband roll-off without
  a low edge, AMR-NB or (`codec="amr_wb"`) AMR-WB, a playout buffer and clock
  drift within ±5 ppm. `network` (`clean`, `good` by default, `fair`, `poor`)
  sets the radio erasures (none, up to 0.1 %, 1 % and 10 % of frames) and the
  adapt rate of the playout buffer. With either codec the upper −3 dB edge re
  1 kHz is at 3.3 to 3.4 kHz and the −10 dB edge at 3.5 kHz (power spectra of
  nine 30 s clips of speech at −18 dBFS, 24 kHz in and out, `clean`,
  deterministic parameters, opencore-amr 0.1.6).
- Profile `voip_opus_fullband` models audio that enters an Internet call as
  samples, captured after the receiver's decoder and playout buffer: a start
  offset of 0 to 20 ms, Opus on a 48 kHz clock on libopus (`bitrate`, 32 kbit/s
  by default), a playout buffer and clock drift within ±5 ppm, with no ambient
  noise, level control or band-edge stage. `network` sets the erasures as in
  `trunk_to_cellular_narrowband`; the playout buffer adapts in `fair` and
  `poor` only. At 24 kHz in and out and 32 kbit/s the response re 1 kHz is 3 dB
  down at 60 Hz and 11.8 kHz, about 3 dB down between 5.5 and 7.8 kHz and 4 to
  5 dB down from there to 8 kHz, where `bitrate="96k"` is flat (band means of
  5 s of white noise at −26 dBFS, deterministic parameters, libopus 1.6.1).
- `PlayoutStartStage`, and `stream_start=True` on `voip_opus_fullband`: the
  start of a stream at a receiver that time-scales speech, after NetEq, the
  jitter buffer in the WebRTC source. For the first 0.56 s it repeats single
  pitch periods (2.5 to 14.9 ms, cross-faded, at most one per 60 ms) while the
  output lags by less than `stretch_ms` (70), then cuts periods while the lag
  is `settle_ms` (30) or more; the lag that is left stays, and the run log
  lists every edit (those of the first row when a batch runs as one call). On
  109 stream starts of synthetic speech (3 s each, median level −18 dBFS,
  48 kHz, seeds 0–4, `good`, libopus 1.6.1): 8 stretches (+67 ms), 5 cuts
  (−42 ms), 26 ms left (medians), the last edit over 1.52 s in at the latest.
  Off by default: no profile version, fingerprint, run log or output changes.

### Removed

- The rate fallbacks deprecated in 0.2.0: `save_audio` without `sr` raises
  `TypeError` where it wrote a 24 kHz header; `analyze_channel` and
  `plot_channel` without `sample_rate` raise `TypeError` where they took the
  signals to be at 24 kHz; a `ResampleStage` whose `from_sr` disagrees with
  the rate the signal arrives at raises `ValueError`, which names both rates,
  where it resampled from the signal's rate, and `phonesim run` / `batch`
  exit with status 1 on such a config. An explicit `None` for `sr` or
  `sample_rate` raises `TypeError` too; `from_sr=None` still takes any rate.

## 0.2.0

### Fixed

- Resampling between rates whose reduced ratio has an upsampling factor above
  16 (44.1, 22.05 and 11.025 kHz against 8, 16, 24, 32 and 48 kHz, among
  others) applies the windowed-sinc low-pass of the other rates at exact output
  positions, so a caller at these rates gets the channel a caller at 24 or
  48 kHz gets, and `ResampleStage(zeros=...)` applies at these ratios too. 0.1.0
  used a FIR and linear interpolation there. Every profile resamples between
  the caller's rate and 8 or 16 kHz on entry and exit, and for a 44.1 kHz
  caller:
  - a 44.1 → 8 → 44.1 kHz round trip was 1.9 dB down at 2 kHz, 4.4 dB at 3 kHz
    and 6.5 dB at 3.4 kHz, and 16 → 44.1 kHz was 2.9 dB down at 5 kHz and
    6.3 dB at 7 kHz;
  - each hop shifted the signal by up to 51 µs, earlier going down and later
    going up, so the shifts cancelled only in a profile that leaves through the
    rate it entered at, with matching input and output rates;
    `voip_to_cellular_narrowband` (in at 16 kHz, out from 8 kHz) came out about
    31 µs late even then;
  - the interpolation positions were computed in float32 and drifted: up to
    about 0.2 samples off after a minute of input and up to 4 samples after ten.

  Output changes wherever such a ratio is resampled: the simulator with an
  input or output rate of 44.1, 22.05 or 11.025 kHz, `load_audio` of a file at
  such a rate (including to the default 24 kHz, so `phonesim run` and `batch`
  on such files change), PESQ in `analyze_channel` at such a rate, and custom
  chains that resample or run a codec stage at such a rate. On 44.1 kHz speech
  through `pstn_narrowband` and `voip_g722_wideband` the difference from 0.1.0
  is 16–27 dB below the output with a 44.1 kHz output rate, and 9.5–21 dB with
  a 24 kHz one, where 0.1.0's shifts did not cancel; through
  `voip_to_cellular_narrowband` it is 13–17 dB, and for `load_audio` to 24 kHz
  20–24 dB below the signal. Resampling between 8, 16, 24, 32 and 48 kHz
  is unchanged, bit for bit.
- `ClockDriftStage` and `SpeedDriftStage` compute where each output sample
  falls in the input exactly (in float64, and in integer arithmetic through the
  new `dsp.linear_resize`). 0.1.0 computed those positions in float32, so their
  error grew along the signal: at 16 kHz, `ClockDriftStage` was up to 0.01
  samples off a few seconds in and 0.09 after a minute, and from 2^23 samples
  (8.7 min) on its positions were whole samples; `SpeedDriftStage` was up to
  0.09 samples off after a minute and 1.6 after ten. A run therefore changes,
  at any sample rate, when its drift stage draws a drift: every randomized run
  that draws at least 0.5 ppm of clock drift or any speed drift (only
  `stress_multi_transcode` has a speed-drift stage), and deterministic runs of
  custom drift stages whose deterministic draw is a drift, such as
  `ClockDriftStage(ppm=40)`. Deterministic runs of the built-in profiles
  (`randomize=False`, `--deterministic`) draw no drift and are unchanged at 8,
  16, 24, 32 and 48 kHz. On 24 kHz speech, randomized runs differ from 0.1.0
  by about 57–70 dB below the output for 5 s inputs, 37–46 dB for 60 s and
  15–25 dB for 600 s.
- `NoiseStage(color="hum")` computes its time axis in float64; in float32 the
  hum's error grew from 60 dB below it after one minute to 35–40 dB below
  after ten. No profile uses it.
- `dsp.resample` returns an empty signal for an empty input instead of
  raising.

### Changed

- An unset output rate is the input rate. `PhoneCallSimulator` and
  `PhoneCallPipeline` without `output_sample_rate`, `build_profile` without
  `output_sr`, a config without `output_sr`, and `phonesim run` / `batch`
  without `--out-sr` return audio at the input rate. 0.1.0 resampled it to
  24 kHz, so a caller at another input rate that did not set the output rate
  silently got audio at a different rate from its own. Set the output rate to
  24000 to keep 0.1.0's output.
- Profile versions fix the stage chain and its parameters, not the arithmetic
  inside a stage: this release keeps every version although output changes
  (above). Output is reproducible for a given phonesim release, seed, profile
  version and codec build on one machine and torch thread count; phonesim
  0.1.0 still regenerates 0.1.0 output.

### Deprecated

- `save_audio` without `sr` writes a 24 kHz header whatever rate the signal is
  at, now with a `FutureWarning`; from 0.3.0 `sr` is required.
- `analyze_channel` and `plot_channel` without `sample_rate` take the signals
  to be at 24 kHz, now with a `FutureWarning`; from 0.3.0 `sample_rate` is
  required.
- A `ResampleStage` whose `from_sr` disagrees with the rate the signal arrives
  at. `from_sr` was documented as a sanity check but never checked; the stage
  now warns (`FutureWarning`) and resamples from the signal's rate as before.
  From 0.3.0 this raises `ValueError`. `from_sr=None` takes any rate, and the
  built-in profiles' chains line up at every rate.

## 0.1.0

- Seven profiles, each a seeded model of one call path: `pstn_narrowband`
  (analogue loop into a G.711 exchange), `pstn_g726` (PSTN over G.726 ADPCM),
  `voip_opus_wideband` (WebRTC/VoIP over Opus), `voip_g722_wideband` (SIP HD
  voice over G.722), `voip_to_cellular_wideband` (VoIP into an AMR-WB HD-voice
  call), `voip_to_cellular_narrowband` (VoIP into an ordinary AMR-NB mobile
  call; the default) and `stress_multi_transcode` (a synthetic stress chain,
  not a real route).
- Real codecs only: G.711 with the ITU-T segmented coder in-process; G.722,
  G.726, AMR-NB and AMR-WB through ffmpeg; Opus through ffmpeg or the libopus
  shared library. AMR and Opus decode with `libopencore_amrnb`,
  `libopencore_amrwb` and `libopus`; algorithmic delay is compensated. A
  profile whose codec this machine cannot run raises `CodecUnavailableError`
  when built.
- Frame erasures in `CodecStage`, concealed on the receiving side. AMR and
  Opus frames are removed from the coded stream before the decoder: AMR runs
  its decoder's error concealment, which carries the error into the following
  frames; libopus decodes from the next packet's in-band FEC when it carries
  one, otherwise its PLC. G.711, G.722 and G.726 are decoded in full and the
  erased frames are replaced in the decoded PCM by the ITU-T G.711 Appendix I
  waveform substitution (`phonesim.plc`).
- Send-side speech level and ambient noise, codec- and handset-defined band
  edges, adaptive playout, clock drift in ppm, and the stress chain's
  packet-loss, jitter-buffer, AGC, noise, clipping, speed-drift and
  time-offset stages.
- Profile versions: `name@N`; a bare name is the latest. A version fixes the
  stage chain and its parameters; the codec build and decoder are recorded in
  the run log, not versioned. `phonesim info` lists versions.
- Reproducibility: a seed drives one `torch.Generator`; the same input, seed,
  profile version and codec build give the same output on one machine and
  torch thread count. `per_example=True` gives each row of a batch its own
  call, seeded by `row_seeds`. The run log has one line per stage.
- `analyze_channel` (aligned SNR, band energies, high-frequency energy,
  optional PESQ and STOI, caller-supplied `metrics=`) and `plot_channel`.
- `phonesim` CLI (`info`, `run`, `analyze`, `batch`) and YAML/JSON pipeline
  configs.
- Tests pin every profile version's stage chain, parameters and run log; CI
  runs them on a distro ffmpeg (AMR tests skip) and on a static AMR-capable
  build pinned by sha256.
