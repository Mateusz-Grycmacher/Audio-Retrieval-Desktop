"""S3: PyAV audio extraction and AVI timing (HLD §6.7).

Runs on generated AVI files (always) and on the client's sample when ARD_TEST_MEDIA is set.
Client files are reported by neutral IDs only (sample_01, ...): no names, no content.
"""

from __future__ import annotations

import os
import shutil
import struct
import time
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from _common import OUT, save

SR = 16_000
GEN_SECONDS = 180


# --- Synthetic media --------------------------------------------------------


def _audio_signal(seconds: int, rate: int) -> np.ndarray:
    """Tones of changing pitch and loudness with silent gaps, so VBR really varies."""
    t = np.arange(seconds * rate) / rate
    freq = 200 + 150 * np.sin(2 * np.pi * t / 37)
    sig = 0.4 * np.sin(2 * np.pi * np.cumsum(freq) / rate)
    sig *= (np.sin(2 * np.pi * t / 11) > -0.6).astype(np.float64)  # gaps of silence
    rng = np.random.default_rng(0)
    sig += 0.02 * rng.standard_normal(t.size) * (t % 20 < 7)  # noisy passages
    return sig.astype(np.float32)


def make_avi(path: Path, vcodec: str, acodec: str, *, vbr: bool = False) -> None:
    rate = 44_100 if acodec != "ac3" else 48_000
    with av.open(str(path), "w", format="avi") as out:
        v = out.add_stream(vcodec, rate=5)
        v.width, v.height, v.pix_fmt = 160, 120, "yuvj420p" if vcodec == "mjpeg" else "yuv420p"
        if vcodec == "mpeg4":
            v.codec_context.gop_size = 50  # sparse keyframes, like Xvid (every 10 s)
        a = out.add_stream(acodec, rate=rate, layout="mono")
        if vbr:
            a.codec_context.flags |= av.codec.context.Flags.qscale
            a.codec_context.global_quality = 4 * 118  # LAME -V4
        elif acodec in ("mp3", "libmp3lame", "ac3"):
            a.codec_context.bit_rate = 128_000
        sig = _audio_signal(GEN_SECONDS, rate)
        fmt = "s16" if acodec == "pcm_s16le" else a.codec_context.format.name
        chunk = 1152 if acodec in ("mp3", "libmp3lame") else (1536 if acodec == "ac3" else 1024)
        pts = 0
        for i in range(0, sig.size - chunk, chunk):
            block = sig[i : i + chunk]
            if fmt.startswith("s16"):
                data = (block * 32767).astype(np.int16)[None, :]
                frame = av.AudioFrame.from_ndarray(data, format="s16", layout="mono")
            else:
                frame = av.AudioFrame.from_ndarray(block[None, :], format="fltp", layout="mono")
            frame.sample_rate, frame.pts, frame.time_base = rate, pts, Fraction(1, rate)
            pts += chunk
            for p in a.encode(frame):
                out.mux(p)
        for p in a.encode(None):
            out.mux(p)
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        for n in range(GEN_SECONDS * 5):
            img[:] = (n * 3) % 255
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = n
            for p in v.encode(vf):
                out.mux(p)
        for p in v.encode(None):
            out.mux(p)


def strip_index(src: Path, dst: Path) -> None:
    """Copy an AVI and rename its idx1 chunk to JUNK (simulates an interrupted recording)."""
    shutil.copyfile(src, dst)
    data = bytearray(dst.read_bytes())
    pos = data.rfind(b"idx1")
    if pos > 0:
        data[pos : pos + 4] = b"JUNK"
        dst.write_bytes(bytes(data))


# --- Analysis ---------------------------------------------------------------


def riff_chunks(path: Path) -> dict:
    """Top-level RIFF structure: idx1 present, OpenDML (AVIX / indx) present."""
    found = {"idx1": False, "AVIX": False, "odml_indx": False}
    with path.open("rb") as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            tag, size, form = hdr[:4], struct.unpack("<I", hdr[4:8])[0], hdr[8:12]
            if tag != b"RIFF":
                break
            if form == b"AVIX":
                found["AVIX"] = True
            end = f.tell() - 4 + size
            while f.tell() < end - 8:
                ch = f.read(8)
                if len(ch) < 8:
                    break
                ctag, csize = ch[:4], struct.unpack("<I", ch[4:8])[0]
                if ctag == b"idx1":
                    found["idx1"] = True
                if ctag == b"LIST":
                    head = f.read(min(csize, 4096))
                    if b"indx" in head:
                        found["odml_indx"] = True
                    f.seek(csize - len(head) + (csize & 1), os.SEEK_CUR)
                else:
                    f.seek(csize + (csize & 1), os.SEEK_CUR)
            f.seek(end + (size & 1))
    return found


def analyze(path: Path) -> dict:
    stat_before = path.stat()
    r: dict = {"size_mb": round(stat_before.st_size / 2**20, 1)}
    r.update(riff_chunks(path))
    with av.open(str(path)) as c:
        r["format"] = c.format.name
        r["header_duration_s"] = round(c.duration / 1e6, 3) if c.duration else None
        vs = c.streams.video[0] if c.streams.video else None
        as_ = c.streams.audio[0]
        r["video_codec"] = vs.codec_context.name if vs else None
        r["audio_codec"] = as_.codec_context.name
        r["audio_rate"] = as_.rate
        r["audio_bit_rate"] = as_.bit_rate
        if vs is not None and vs.frames and vs.average_rate:
            r["video_duration_s"] = round(float(vs.frames / vs.average_rate), 3)

        # Decode the whole audio track to 16 kHz mono; time = number of decoded samples.
        res = av.AudioResampler(format="s16", layout="mono", rate=SR)
        samples, packets, sizes, gaps = 0, 0, [], 0
        expected_pts = None
        t0 = time.perf_counter()
        for packet in c.demux(as_):
            if packet.size:
                sizes.append(packet.size)
            packets += 1
            for frame in packet.decode():
                if (
                    frame.pts is not None
                    and expected_pts is not None
                    and abs(frame.pts - expected_pts) > frame.samples  # pts discontinuity
                ):
                    gaps += 1
                if frame.pts is not None:
                    expected_pts = frame.pts + frame.samples * (
                        as_.time_base.denominator // (as_.rate * as_.time_base.numerator) or 1
                    )
                for out in res.resample(frame):
                    samples += out.samples
        for out in res.resample(None):
            samples += out.samples
        elapsed = time.perf_counter() - t0
        r["decoded_audio_s"] = round(samples / SR, 3)
        r["decode_speed_x_realtime"] = round(samples / SR / elapsed, 1)
        r["audio_packets"] = packets
        r["packet_size_cv"] = round(float(np.std(sizes) / np.mean(sizes)), 3) if sizes else None
        r["pts_discontinuities"] = gaps
        if r.get("header_duration_s"):
            r["decoded_minus_header_s"] = round(r["decoded_audio_s"] - r["header_duration_s"], 3)
        if r.get("video_duration_s"):
            r["decoded_minus_video_s"] = round(r["decoded_audio_s"] - r["video_duration_s"], 3)

    # Seek test: where does the first audio frame land after seeking to a target time?
    targets = [t for t in (30, 90, 0.5 * r["decoded_audio_s"], r["decoded_audio_s"] - 20) if t > 0]
    errs = []
    t0 = time.perf_counter()
    with av.open(str(path)) as c:
        as_ = c.streams.audio[0]
        for target in targets:
            c.seek(int(target / as_.time_base), stream=as_, backward=True)
            for frame in c.decode(as_):
                if frame.time is not None:
                    errs.append(round(frame.time - target, 3))
                    break
    r["seek_audio_errors_s"] = errs
    r["seek_ms_avg"] = round((time.perf_counter() - t0) * 1000 / max(len(targets), 1), 1)

    stat_after = path.stat()
    r["unmodified"] = (stat_before.st_size, stat_before.st_mtime_ns) == (
        stat_after.st_size,
        stat_after.st_mtime_ns,
    )
    return r


def main() -> None:
    gen = OUT / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    variants = {
        "mpeg4_mp3vbr": ("mpeg4", "libmp3lame", True),
        "mpeg4_mp3cbr": ("mpeg4", "libmp3lame", False),
        "mjpeg_pcm": ("mjpeg", "pcm_s16le", False),
        "h264_ac3": ("libx264", "ac3", False),
    }
    report: dict = {"pyav": av.__version__, "generated": {}, "client": {}}
    for name, (vc, ac, vbr) in variants.items():
        p = gen / f"{name}.avi"
        if not p.exists():
            make_avi(p, vc, ac, vbr=vbr)
        report["generated"][name] = analyze(p)
    noidx = gen / "mpeg4_mp3vbr_noindex.avi"
    strip_index(gen / "mpeg4_mp3vbr.avi", noidx)
    report["generated"]["mpeg4_mp3vbr_noindex"] = analyze(noidx)

    media = os.environ.get("ARD_TEST_MEDIA")
    if media:
        files = sorted(Path(media).rglob("*.avi")) + sorted(Path(media).rglob("*.AVI"))
        for i, f in enumerate(files, 1):
            try:
                report["client"][f"sample_{i:02d}"] = analyze(f)
            except Exception as exc:  # report by ID, never by name
                report["client"][f"sample_{i:02d}"] = {"error": type(exc).__name__}
    else:
        report["client"] = "ARD_TEST_MEDIA not set"
    save("avi_audio", report)


if __name__ == "__main__":
    main()
