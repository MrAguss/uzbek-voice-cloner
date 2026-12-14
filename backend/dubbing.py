"""Video dubbing: synthesize Uzbek segments in a cloned voice and mux into a video."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from array import array
from pathlib import Path
from typing import Optional

_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


def _ts(s: str) -> float:
    m = _TS.search(s)
    if not m:
        raise ValueError(f"bad timestamp: {s!r}")
    h, mi, se, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_srt(text: str) -> list[dict]:
    """Parse SRT text into [{'start','end','text'}]."""
    segments = []
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l for l in block.split("\n") if l.strip()]
        idx = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if idx is None:
            continue
        a, b = lines[idx].split("-->")
        body = " ".join(l.strip() for l in lines[idx + 1:])
        body = re.sub(r"<[^>]+>", "", body).strip()
        if body:
            segments.append({"start": _ts(a), "end": _ts(b), "text": body})
    return segments


def load_segments(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("segments", [])
    return [{"start": float(s["start"]), "end": float(s["end"]), "text": str(s["text"])} for s in data]


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-1500:]}")
    return r.stdout


def probe_duration(path: Path, stream: Optional[str] = None) -> float:
    if not shutil.which("ffprobe"):
        import av
        with av.open(str(path)) as c:
            return float(c.duration / av.time_base) if c.duration else 0.0
    try:
        cmd = ["ffprobe", "-v", "error"]
        if stream:
            cmd += ["-select_streams", stream]
        cmd += ["-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)]
        out = _run(cmd).strip()
        if out:
            return float(out)
    except Exception:
        pass
    try:
        import av
        with av.open(str(path)) as c:
            return float(c.duration / av.time_base) if c.duration else 0.0
    except Exception:
        return 0.0


def has_audio(path: Path) -> bool:
    try:
        if not shutil.which("ffprobe"):
            import av
            with av.open(str(path)) as c:
                return bool(c.streams.audio)
        out = _run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                    "stream=index", "-of", "csv=p=0", str(path)])
        return bool(out.strip())
    except Exception:
        try:
            import av
            with av.open(str(path)) as c:
                return bool(c.streams.audio)
        except Exception:
            return False


def _atempo_chain(ratio: float) -> str:
    """Chain ffmpeg atempo filters for any ratio (e.g. 0.25 to 4.0 or wider)."""
    if ratio <= 0:
        return "atempo=1.0"
    ratio = max(0.25, min(4.0, ratio))
    filters = []
    r = ratio
    while r > 2.0:
        filters.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        filters.append("atempo=0.5")
        r /= 0.5
    if abs(r - 1.0) > 0.005:
        filters.append(f"atempo={r:.4f}")
    return ",".join(filters) if filters else "atempo=1.0"


def dub_video(
    video_path: Path,
    segments: Optional[list[dict]] = None,
    engine = None,
    reference_audio_path: Optional[Path] = None,
    out_path: Path = None,
    keep_original_volume: float = 0.0,
    fit_mode: str = "stretch",
    text: Optional[str] = None,
) -> dict:
    video_path, out_path = Path(video_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video_path)
    if duration <= 0:
        duration = 10.0

    if not segments:
        if text:
            segments = [{"start": 0.0, "end": duration, "text": text.strip()}]
        else:
            raise ValueError("no segments or text to dub")

    if fit_mode not in ("stretch", "none"):
        raise ValueError("fit_mode must be 'stretch' or 'none'")

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return _dub_video_pyav(video_path, segments, engine, reference_audio_path,
                                out_path, keep_original_volume, fit_mode, duration=duration)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inputs: list[tuple[Path, float]] = []
        for i, seg in enumerate(segments):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", duration))
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            raw = td / f"seg{i}.wav"
            engine.synthesize(seg_text, raw, reference_audio_path)
            clip = raw
            slot = end - start
            if fit_mode == "stretch" and slot > 0.05:
                clen = probe_duration(raw)
                if clen > 0 and abs(clen - slot) > 0.05:
                    fitted = td / f"seg{i}_fit.wav"
                    ratio = clen / slot
                    _run(["ffmpeg", "-y", "-i", str(raw), "-filter:a",
                          _atempo_chain(ratio), "-ar", "24000", "-ac", "1", str(fitted)])
                    clip = fitted
            inputs.append((clip, start))
        if not inputs:
            raise ValueError("all segments were empty")

        cmd = ["ffmpeg", "-y", "-i", str(video_path)]
        for clip, _ in inputs:
            cmd += ["-i", str(clip)]
        parts, labels = [], []
        for n, (_, start) in enumerate(inputs, start=1):
            ms = int(round(start * 1000))
            parts.append(f"[{n}:a]aresample=24000,aformat=channel_layouts=mono,adelay={ms}:all=1[d{n}]")
            labels.append(f"[d{n}]")
        parts.append("".join(labels) +
                     f"amix=inputs={len(labels)}:normalize=0:dropout_transition=0,"
                     f"apad,atrim=0:{duration:.3f}[dub]")
        final = "[dub]"
        if keep_original_volume > 0 and has_audio(video_path):
            parts.append(f"[0:a]aresample=24000,aformat=channel_layouts=mono,"
                         f"volume={keep_original_volume}[orig]")
            parts.append(f"[dub][orig]amix=inputs=2:normalize=0:duration=longest[mix]")
            parts.append(f"[mix]atrim=0:{duration:.3f}[mix_trimmed]")
            final = "[mix_trimmed]"
        cmd += ["-filter_complex", ";".join(parts), "-map", "0:v:0", "-map", final,
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.3f}",
                "-movflags", "+faststart", str(out_path)]
        _run(cmd)

    status = getattr(engine, "status", None)
    return {
        "filename": out_path.name,
        "duration": round(probe_duration(out_path), 3),
        "segments": len(inputs),
        "engine": getattr(status, "engine", None) or getattr(status, "mode", None) or type(engine).__name__,
    }


# ---------------------------------------------------------------------------
# Fallback used when the ffmpeg/ffprobe CLIs are not installed: PyAV (`pip install av`)
# ---------------------------------------------------------------------------
_SR = 24000


def _av_decode(path: Path, sr: int = _SR) -> array:
    import av
    out = array("h")
    try:
        with av.open(str(path)) as c:
            if not c.streams.audio:
                return out
            rs = av.AudioResampler(format="s16", layout="mono", rate=sr)
            frames = []
            for f in c.decode(audio=0):
                frames += rs.resample(f)
            frames += rs.resample(None)
            for f in frames:
                out.frombytes(bytes(f.planes[0])[: f.samples * 2])
    except Exception:
        pass
    return out


def _av_frame(samples: array, pos: int, sr: int = _SR):
    import av
    f = av.AudioFrame(format="s16", layout="mono", samples=len(samples))
    buf = samples.tobytes()
    f.planes[0].update(buf + b"\x00" * (f.planes[0].buffer_size - len(buf)))
    f.sample_rate = sr
    f.pts = pos
    f.time_base = __import__("fractions").Fraction(1, sr)
    return f


def _av_atempo(samples: array, ratio: float, sr: int = _SR) -> array:
    import av
    if ratio <= 0:
        return samples
    ratio = max(0.25, min(4.0, ratio))
    steps = []
    r = ratio
    while r > 2.0:
        steps.append(2.0)
        r /= 2.0
    while r < 0.5:
        steps.append(0.5)
        r /= 0.5
    if abs(r - 1.0) > 0.005:
        steps.append(r)
    if not steps:
        return samples

    curr = samples
    for step_ratio in steps:
        g = av.filter.Graph()
        src = g.add_abuffer(sample_rate=sr, format="s16", layout="mono",
                            time_base=__import__("fractions").Fraction(1, sr))
        tempo = g.add("atempo", f"{step_ratio:.4f}")
        sink = g.add("abuffersink")
        src.link_to(tempo)
        tempo.link_to(sink)
        g.configure()
        out = array("h")

        def drain():
            while True:
                try:
                    fr = sink.pull()
                except (av.error.BlockingIOError, av.error.EOFError):
                    return
                out.frombytes(bytes(fr.planes[0])[: fr.samples * 2])

        step = 4096
        for i in range(0, len(curr), step):
            src.push(_av_frame(curr[i:i + step], i, sr))
            drain()
        src.push(None)
        drain()
        curr = out
    return curr


def _dub_video_pyav(video_path, segments, engine, reference_audio_path, out_path,
                    keep_original_volume, fit_mode, duration=None) -> dict:
    import av

    with av.open(str(video_path)) as c:
        dur = float(c.duration / av.time_base) if c.duration else (duration or 10.0)
    total = int(dur * _SR)
    mix = [0] * total
    used = 0
    with tempfile.TemporaryDirectory() as td:
        for i, seg in enumerate(segments):
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", dur))
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            raw = Path(td) / f"seg{i}.wav"
            engine.synthesize(seg_text, raw, reference_audio_path)
            clip = _av_decode(raw)
            slot = end - start
            if fit_mode == "stretch" and slot > 0.05 and len(clip):
                clen = len(clip) / _SR
                if clen > 0 and abs(clen - slot) > 0.05:
                    clip = _av_atempo(clip, clen / slot)
            off = int(start * _SR)
            for j, v in enumerate(clip):
                if off + j >= total:
                    break
                mix[off + j] += v
            used += 1
    if not used:
        raise ValueError("all segments were empty")
    if keep_original_volume > 0:
        orig = _av_decode(video_path)
        for j in range(min(len(orig), total)):
            mix[j] += int(orig[j] * keep_original_volume)
    final = array("h", (max(-32768, min(32767, v)) for v in mix))

    with av.open(str(video_path)) as inp, av.open(str(out_path), "w", format="mp4") as out:
        vin = inp.streams.video[0]
        vout = out.add_stream_from_template(vin)
        aout = out.add_stream("aac", rate=_SR, layout="mono")
        for pkt in inp.demux(vin):
            if pkt.dts is None:
                continue
            pkt.stream = vout
            out.mux(pkt)
        step = 1024
        for i in range(0, len(final), step):
            for pkt in aout.encode(_av_frame(final[i:i + step], i)):
                out.mux(pkt)
        for pkt in aout.encode(None):
            out.mux(pkt)

    status = getattr(engine, "status", None)
    with av.open(str(out_path)) as c:
        res_dur = round(float(c.duration / av.time_base), 3) if c.duration else dur
    return {"filename": out_path.name, "duration": res_dur, "segments": used,
            "engine": getattr(status, "mode", None) or type(engine).__name__}
