#!/usr/bin/env bash
# Build an AMR-capable ffmpeg into PREFIX: opencore-amr with
# opencore-amr-gain-history.patch, vo-amrwbenc, and ffmpeg with only the
# codecs, formats, filter and protocols that phonesim and its tests call.
# Needs curl, patch, a C and C++ toolchain, make, pkg-config and the libopus development files.
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
mkdir -p "$1"
prefix=$(cd "$1" && pwd)
[[ $prefix != *[[:space:]]* ]] || { echo "$0: PREFIX must not contain whitespace: $prefix" >&2; exit 2; }
patch=$(cd "$(dirname "$0")" && pwd)/opencore-amr-gain-history.patch
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

command -v sha256sum >/dev/null || sha256sum() { shasum -a 256 "$@"; }

fetch() {  # URL SHA256
    local file=${1##*/}
    curl -fsSL --retry 3 --retry-all-errors -o "$file" "$1"
    echo "$2  $file" | sha256sum -c -
    tar xf "$file"
}

sf=https://downloads.sourceforge.net/project/opencore-amr
fetch "$sf/opencore-amr/opencore-amr-0.1.6.tar.gz" 483eb4061088e2b34b358e47540b5d495a96cd468e361050fae615b1809dc4a1
fetch "$sf/vo-amrwbenc/vo-amrwbenc-0.1.3.tar.gz" 5652b391e0f0e296417b841b02987d3fd33e6c0af342c69542cbb016a71d9d4e
fetch https://ffmpeg.org/releases/ffmpeg-7.0.2.tar.xz 8646515b638a3ad303e23af6a3587734447cb8fc0a0c064ecdb8e95c4fd8b389
patch -d opencore-amr-0.1.6 -p1 < "$patch"

jobs=$(getconf _NPROCESSORS_ONLN)
# Without these flags the AMR-NB decoder is not bit-exact with the 3GPP reference decoder (Apple clang 21).
flags="-O2 -fwrapv -fno-strict-aliasing"
for lib in opencore-amr-0.1.6 vo-amrwbenc-0.1.3; do
    (
        cd "$lib"
        ./configure --prefix="$prefix" --disable-shared CFLAGS="$flags" CXXFLAGS="$flags"
        make -j"$jobs"
        make install
    )
done

# The amr demuxer splits frames with the amr parser; the raw PCM formats and
# the pipe protocol serve tests/test_g711.py. Without x86asm no nasm is needed.
cd ffmpeg-7.0.2
./configure --prefix="$prefix" --extra-cflags="-I$prefix/include" --extra-ldflags="-L$prefix/lib" \
    --disable-everything --disable-autodetect --disable-doc --disable-debug --disable-x86asm \
    --disable-ffplay --disable-ffprobe --disable-network --disable-avdevice --disable-swscale \
    --enable-version3 --enable-libopencore-amrnb --enable-libopencore-amrwb --enable-libvo-amrwbenc \
    --enable-libopus \
    --enable-encoder=pcm_s16le,pcm_mulaw,pcm_alaw,adpcm_g722,adpcm_g726,libopus,libopencore_amrnb,libvo_amrwbenc \
    --enable-decoder=pcm_s16le,pcm_mulaw,pcm_alaw,adpcm_g722,adpcm_g726,libopus,libopencore_amrnb,libopencore_amrwb \
    --enable-muxer=wav,ogg,amr,pcm_s16le,pcm_mulaw,pcm_alaw \
    --enable-demuxer=wav,ogg,amr,pcm_s16le,pcm_mulaw,pcm_alaw \
    --enable-parser=amr --enable-filter=aresample --enable-protocol=file,pipe
make -j"$jobs"
make install
