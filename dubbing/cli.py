"""CLI: python -m dubbing.cli --video in.mp4 --voice voice.wav --srt subs.srt --out out.mp4"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from backend.dubbing import dub_video, load_segments, parse_srt, probe_duration
from backend.tts_engine import UzbekVoiceEngine


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dubbing.cli", description="Dub a video into Uzbek with a cloned voice")
    p.add_argument("--video", required=True, type=Path)
    p.add_argument("--voice", type=Path, help="reference voice wav (storage/voices/<id>.wav)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--srt", type=Path, help="SRT file with Uzbek text")
    g.add_argument("--segments", type=Path, help="JSON [{start,end,text}]")
    g.add_argument("--text", help="single full-length narration")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--keep-original-volume", type=float, default=0.0)
    p.add_argument("--fit-mode", choices=["stretch", "none"], default="stretch")
    p.add_argument("--mode", default=None, help="TTS mode override (demo|auto|chatterbox)")
    a = p.parse_args(argv)

    if not a.video.exists():
        p.error(f"video not found: {a.video}")
    if a.voice and not a.voice.exists():
        p.error(f"voice not found: {a.voice}")
    if a.srt:
        segs = parse_srt(a.srt.read_text(encoding="utf-8"))
    elif a.segments:
        segs = load_segments(a.segments)
    else:
        segs = [{"start": 0.0, "end": probe_duration(a.video), "text": a.text}]
    engine = UzbekVoiceEngine(mode=a.mode)
    res = dub_video(a.video, segs, engine, a.voice, a.out, a.keep_original_volume, a.fit_mode)
    res["output"] = str(a.out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
