"""Run one clip through a digital-entry profile under each ``network`` condition.

Usage:
    python examples/network_conditions.py --in input.wav --out-dir conditions \\
        --profile trunk_to_cellular_narrowband --seed 0

Prints the run log of each call: what it drew, how many frames it lost and how they were concealed. One seed gives
the four calls the same start offset and clock drift, so they differ by the condition only. Without ``--in`` a 10 s
synthetic multi-tone is used (an Opus encoder is told the loss 5 s in). The default profile needs libopus,
``trunk_to_cellular_narrowband`` an AMR-capable ffmpeg. ``--stream-start`` adds the receiver's edits at the start
of a stream, which only ``voip_opus_fullband`` takes.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from phonesim import CodecUnavailableError, PhoneCallSimulator, load_audio, save_audio

NETWORKS = ("clean", "good", "fair", "poor")


def _synthetic_24k(dur=10.0, sr=24000):
    t = np.arange(int(sr * dur)) / sr
    sig = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (300, 1500, 4000, 8000))
    return sig.astype(np.float32), sr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="infile", default=None, help="input WAV (default: synthetic tone)")
    ap.add_argument("--out-dir", dest="out_dir", default="conditions", help="gets one WAV per condition")
    ap.add_argument("--profile", default="voip_opus_fullband",
                    choices=("voip_opus_fullband", "trunk_to_cellular_narrowband"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stream-start", action="store_true", help="voip_opus_fullband only")
    args = ap.parse_args()
    if args.infile and not os.path.isfile(args.infile):
        ap.error(f"input file not found: {args.infile}")
    if args.stream_start and args.profile != "voip_opus_fullband":
        ap.error("--stream-start needs --profile voip_opus_fullband")

    if args.infile:
        x, sr = load_audio(args.infile, sr=24000)
    else:
        x, sr = _synthetic_24k()
        print("No --in given; using a synthetic 10 s multi-tone at 24 kHz.")

    os.makedirs(args.out_dir, exist_ok=True)
    for network in NETWORKS:
        params = {"network": network}
        if args.stream_start:
            params["stream_start"] = True
        try:
            sim = PhoneCallSimulator(profile=args.profile, profile_params=params)
        except CodecUnavailableError as e:
            sys.exit(f"phonesim: {e}")
        y, log = sim(x, seed=args.seed, return_log=True)
        out = os.path.join(args.out_dir, f"{network}.wav")
        save_audio(out, y, sr=sim.output_sample_rate)
        print(f"{network} -> {out}")
        print("\n".join(f"  {line}" for line in log))


if __name__ == "__main__":
    main()
