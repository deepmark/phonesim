"""Degrade a batch as independent calls, the mode for data generation.

Usage:
    python examples/batch.py --in-dir clips --out-dir degraded \\
        --profile voip_to_cellular_narrowband --seed 0

``per_example=True`` gives each row of a ``[B, T]`` batch its own call, all drawn from one seed, so the batch
repeats exactly; the run log has each call's lines under its row number. Without ``--in-dir`` four copies of a 2 s
synthetic multi-tone are used; with it the WAVs are loaded at 24 kHz and cut to the shortest. The default profile
needs no codec tools.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

from phonesim import CodecUnavailableError, PhoneCallSimulator, load_audio, save_audio


def _synthetic_24k(rows=4, dur=2.0, sr=24000):
    t = np.arange(int(sr * dur)) / sr
    sig = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (300, 1500, 4000, 8000))
    return [sig.astype(np.float32)] * rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", dest="in_dir", default=None, help="directory of WAVs (default: synthetic tone)")
    ap.add_argument("--out-dir", dest="out_dir", default="batch", help="gets one WAV per row")
    ap.add_argument("--profile", default="pstn_narrowband")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.in_dir:
        files = sorted(glob.glob(os.path.join(args.in_dir, "*.wav")))
        if not files:
            ap.error(f"no .wav files in {args.in_dir}")
        clips = [load_audio(f, sr=24000)[0] for f in files]
        names = [os.path.basename(f) for f in files]
    else:
        clips = _synthetic_24k()
        names = [f"row{i}.wav" for i in range(len(clips))]
        print("No --in-dir given; using four copies of a synthetic 2 s multi-tone at 24 kHz.")
    n = min(len(c) for c in clips)
    x = torch.from_numpy(np.stack([c[:n] for c in clips]))  # [B, T]

    try:
        sim = PhoneCallSimulator(profile=args.profile)
    except KeyError as e:
        ap.error(e.args[0])
    except CodecUnavailableError as e:
        sys.exit(f"phonesim: {e}")
    y, log = sim(x, seed=args.seed, per_example=True, return_log=True)
    print(f"{len(x)} rows of {n / 24000:.1f} s through {args.profile}, seed {args.seed}")
    print("\n".join(f"  {line}" for line in log))
    print(f"same seed, same batch: {torch.equal(y, sim(x, seed=args.seed, per_example=True))}")

    os.makedirs(args.out_dir, exist_ok=True)
    for name, row in zip(names, y):
        save_audio(os.path.join(args.out_dir, name), row, sr=sim.output_sample_rate)
    print(f"Wrote {len(names)} files to {args.out_dir}")


if __name__ == "__main__":
    main()
