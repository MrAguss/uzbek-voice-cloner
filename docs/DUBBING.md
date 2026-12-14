# Dubbing videos into Uzbek with a cloned voice

Requirements: `ffmpeg`/`ffprobe` (`sudo apt-get install -y ffmpeg`), project deps installed.
Use `TTS_MODE=demo` for a quick pipeline test (placeholder tones, not speech); real cloning needs the GPU chatterbox engine.

## Agent workflow

1. **Voice (once).** Put a clean 10–30 s WAV of the user's voice in `storage/voices/<id>.wav`
   (or upload it through `POST /api/voices`).
2. **Get the Uzbek script.** The agent watches/transcribes the source video itself, translates to Uzbek,
   and writes an SRT (`subs.srt`) or JSON (`seg.json`: `[{"start":0.0,"end":3.2,"text":"..."}]`).
   Times are seconds in the original video. Keep each line short enough to fit its slot.
3. **Run the CLI** from the project root:

```bash
python -m dubbing.cli --video in.mp4 --voice storage/voices/<id>.wav --srt subs.srt --out out.mp4
python -m dubbing.cli --video in.mp4 --voice storage/voices/<id>.wav --segments seg.json --out out.mp4
python -m dubbing.cli --video in.mp4 --voice storage/voices/<id>.wav --text "Butun video uchun matn" --out out.mp4
```

Options: `--keep-original-volume 0.15` (mix original audio quietly, default 0 = replaced),
`--fit-mode stretch|none` (stretch time-fits each clip to its slot with `atempo`, clamped 0.7–1.6),
`--mode demo|auto|chatterbox`.
The CLI prints JSON: `filename, duration, segments, engine, output`.

4. **Alternatively** call `POST /api/dub` (wired by the backend) with the same inputs.
5. **Verify**: `ffprobe -v error -show_entries stream=codec_type -of csv=p=0 out.mp4` should list `video` and `audio`.

## Python API

```python
from backend.dubbing import dub_video, parse_srt
dub_video(Path("in.mp4"), parse_srt(srt_text), engine, Path("voice.wav"), Path("out.mp4"))
```

The video stream is copied (`-c:v copy`), so dubbing is fast and lossless for video.
Clips longer than their slot (after the 1.6x clamp) are not cut; they may overlap the next segment, so shorten the text.
