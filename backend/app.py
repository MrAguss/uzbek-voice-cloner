from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import uuid
import wave
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.tts_engine import UzbekVoiceEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uzbek_voice_cloner.api")

BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(BASE_DIR / "storage")))
VOICES_DIR = STORAGE_DIR / "voices"
OUTPUTS_DIR = STORAGE_DIR / "outputs"
DUB_DIR = STORAGE_DIR / "dub"
FRONTEND_DIR = BASE_DIR / "frontend"
VOICES_META_FILE = STORAGE_DIR / "voices.json"
HISTORY_META_FILE = STORAGE_DIR / "history.json"
DUB_META_FILE = STORAGE_DIR / "dub.json"

for d in (STORAGE_DIR, VOICES_DIR, OUTPUTS_DIR, DUB_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Uzbek Voice Cloner",
    description="O'zbek tili uchun open-source ovoz klonlash va matndan audio yaratish studiyasi",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = UzbekVoiceEngine()


def _read_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def _write_json(path: Path, data: list[dict]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _trim_reference_wav_silence(wav_path: Path) -> None:
    """Reference WAV boshidagi va oxiridagi ortiqcha sukunatni ehtiyotkorlik bilan qirqadi."""
    try:
        import numpy as np
        from backend.tts_engine import _trim_silence, _write_wav_mono16

        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            if sr <= 0 or n_frames < int(sr * 1.0):
                return
            raw = wf.readframes(n_frames)
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
        trimmed = _trim_silence(
            arr,
            sr,
            rms_floor=0.004,
            rel_thresh=0.015,
            keep_lead_sec=0.10,
            keep_trail_sec=0.15,
        )
        # Qirqilgandan keyin yetarli ovoz qolsagina yozamiz (juda sokin audio yo'qolmasligi uchun)
        if trimmed.size >= int(sr * 0.8) and trimmed.size < arr.size:
            _write_wav_mono16(wav_path, trimmed, sr)
    except Exception as exc:
        logger.debug("Reference WAV silence trim o'tkazib yuborildi: %s", exc)


def _convert_to_wav_if_needed(src_path: Path, dst_path: Path) -> Path:
    """Convert any uploaded audio (including wav/mp3/ogg/webm/m4a/flac) to clean 24kHz mono 16-bit PCM WAV."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(dst_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 44:
            if src_path != dst_path:
                src_path.unlink(missing_ok=True)
            _trim_reference_wav_silence(dst_path)
            return dst_path
        dst_path.unlink(missing_ok=True)

    # Fallback if ffmpeg is unavailable or failed
    if src_path.suffix.lower() == ".wav":
        if src_path != dst_path:
            shutil.move(str(src_path), str(dst_path))
        _trim_reference_wav_silence(dst_path)
        return dst_path

    return src_path


def _get_wav_duration(path: Path) -> Optional[float]:
    if path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 2) if rate else None
    except Exception:
        return None


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "status": asdict(engine.status),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
    }


@app.get("/api/voices")
def list_voices():
    voices = _read_json(VOICES_META_FILE)
    existing = [v for v in voices if (VOICES_DIR / v["filename"]).exists()]
    if len(existing) != len(voices):
        _write_json(VOICES_META_FILE, existing)
    return {"voices": existing}


@app.post("/api/voices")
async def upload_voice(
    name: str = Form(..., min_length=1, max_length=80),
    file: UploadFile = File(...),
):
    voice_id = uuid.uuid4().hex[:10]
    ext = Path(file.filename or "sample.wav").suffix.lower() or ".wav"
    if ext not in {".wav", ".mp3", ".ogg", ".webm", ".m4a", ".flac"}:
        raise HTTPException(
            status_code=400,
            detail="Faqat .wav, .mp3, .ogg, .webm, .m4a yoki .flac formatlari qo'llab-quvvatlanadi.",
        )

    raw_path = VOICES_DIR / f"{voice_id}_raw{ext}"
    wav_path = VOICES_DIR / f"{voice_id}.wav"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Yuklangan audio fayl bo'sh.")
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Fayl hajmi 25 MB dan oshmasligi kerak.")

    raw_path.write_bytes(content)
    final_path = _convert_to_wav_if_needed(raw_path, wav_path)
    duration = _get_wav_duration(final_path)
    if duration is not None and duration < 0.1:
        final_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Audio fayl bo'sh yoki buzilgan (davomiyligi 0 soniya).")

    voice_entry = {
        "id": voice_id,
        "name": name.strip(),
        "filename": final_path.name,
        "duration": duration,
        "size_kb": round(final_path.stat().st_size / 1024, 1),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    voices = _read_json(VOICES_META_FILE)
    voices.insert(0, voice_entry)
    _write_json(VOICES_META_FILE, voices)

    return {"voice": voice_entry}


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    voices = _read_json(VOICES_META_FILE)
    target = next((v for v in voices if v["id"] == voice_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Ovoz namunasi topilmadi.")

    (VOICES_DIR / target["filename"]).unlink(missing_ok=True)
    voices = [v for v in voices if v["id"] != voice_id]
    _write_json(VOICES_META_FILE, voices)
    return {"deleted": voice_id}


@app.get("/api/voices/file/{filename}")
def get_voice_file(filename: str):
    safe_name = Path(filename).name
    path = VOICES_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio topilmadi.")
    return FileResponse(path)


@app.post("/api/synthesize")
def synthesize(
    text: str = Form(..., min_length=1, max_length=2000),
    voice_id: Optional[str] = Form(None),
    exaggeration: float = Form(0.35),
    cfg_weight: float = Form(0.50),
):
    reference_path: Optional[Path] = None
    voice_name = "Standart ovoz"

    if voice_id:
        voices = _read_json(VOICES_META_FILE)
        voice = next((v for v in voices if v["id"] == voice_id), None)
        if not voice:
            raise HTTPException(status_code=404, detail="Tanlangan ovoz namunasi topilmadi.")
        candidate = VOICES_DIR / voice["filename"]
        if not candidate.exists():
            raise HTTPException(status_code=404, detail="Ovoz fayli diskda mavjud emas.")
        reference_path = candidate
        voice_name = voice["name"]

    item_id = uuid.uuid4().hex[:10]
    output_filename = f"uz_tts_{item_id}.wav"
    output_path = OUTPUTS_DIR / output_filename

    try:
        meta = engine.synthesize(
            text=text,
            output_path=output_path,
            reference_audio_path=reference_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Synthesis failed")
        raise HTTPException(status_code=500, detail=f"Audio yaratishda xatolik: {exc}") from exc

    entry = {
        "id": item_id,
        "text": text.strip(),
        "voice_id": voice_id,
        "voice_name": voice_name,
        "filename": output_filename,
        "duration": meta["duration"],
        "sample_rate": meta["sample_rate"],
        "engine": meta["engine"],
        "exaggeration": exaggeration,
        "cfg_weight": cfg_weight,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    history = _read_json(HISTORY_META_FILE)
    history.insert(0, entry)
    _write_json(HISTORY_META_FILE, history[:50])

    return {"item": entry}


@app.get("/api/history")
def get_history():
    history = _read_json(HISTORY_META_FILE)
    existing = [h for h in history if (OUTPUTS_DIR / h["filename"]).exists()]
    if len(existing) != len(history):
        _write_json(HISTORY_META_FILE, existing)
    return {"history": existing}


@app.delete("/api/history/{item_id}")
def delete_history_item(item_id: str):
    history = _read_json(HISTORY_META_FILE)
    target = next((h for h in history if h["id"] == item_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Tarix yozuvi topilmadi.")

    (OUTPUTS_DIR / target["filename"]).unlink(missing_ok=True)
    (OUTPUTS_DIR / f"{Path(target['filename']).stem}.mp3").unlink(missing_ok=True)
    history = [h for h in history if h["id"] != item_id]
    _write_json(HISTORY_META_FILE, history)
    return {"deleted": item_id}


@app.get("/api/audio/{filename}")
def get_output_audio(filename: str, format: str = "wav"):
    safe_name = Path(filename).name
    path = OUTPUTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio fayl topilmadi.")

    if format.lower().strip() == "mp3":
        mp3_path = OUTPUTS_DIR / f"{path.stem}.mp3"
        if not mp3_path.exists():
            ffmpeg_bin = shutil.which("ffmpeg")
            success = False
            if ffmpeg_bin:
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-i", str(path),
                        "-codec:a", "libmp3lame", "-b:a", "192k", "-ar", "44100",
                        "-af", "aresample=44100,aformat=channel_layouts=stereo",
                        str(mp3_path)
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and mp3_path.exists():
                    success = True

            if not success:
                try:
                    import av
                    with av.open(str(path)) as container_in, av.open(str(mp3_path), "w", format="mp3") as container_out:
                        in_stream = container_in.streams.audio[0] if container_in.streams.audio else None
                        if in_stream:
                            out_stream = container_out.add_stream("mp3", rate=44100)
                            out_stream.bit_rate = 192000
                            for frame in container_in.decode(in_stream):
                                for pkt in out_stream.encode(frame):
                                    container_out.mux(pkt)
                            for pkt in out_stream.encode(None):
                                container_out.mux(pkt)
                            success = mp3_path.exists()
                except Exception as e:
                    logger.exception("PyAV mp3 conversion failed: %s", e)

            if not success or not mp3_path.exists():
                raise HTTPException(status_code=500, detail="MP3 konvertatsiyasida xatolik yuz berdi.")
        return FileResponse(mp3_path, media_type="audio/mpeg", filename=f"{path.stem}.mp3")

    return FileResponse(path, media_type="audio/wav", filename=safe_name)


@app.post("/api/dub")
async def dub_endpoint(
    video: UploadFile = File(...),
    voice_id: Optional[str] = Form(None),
    text: Optional[str] = Form(None),
    segments_json: Optional[str] = Form(None),
    srt_file: Optional[UploadFile] = File(None),
    keep_original_volume: float = Form(0.0),
    fit_mode: str = Form("stretch"),
):
    from backend.dubbing import dub_video, parse_srt, probe_duration

    video_bytes = await video.read()
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Video fayl bo'sh.")

    item_id = uuid.uuid4().hex[:10]
    raw_video_path = DUB_DIR / f"{item_id}_raw{Path(video.filename or 'video.mp4').suffix}"
    out_path = DUB_DIR / f"dubbed_{item_id}.mp4"
    raw_video_path.write_bytes(video_bytes)

    reference_path: Optional[Path] = None
    voice_name = "Standart ovoz"
    if voice_id:
        voices = _read_json(VOICES_META_FILE)
        v_entry = next((v for v in voices if v["id"] == voice_id), None)
        if not v_entry:
            raise HTTPException(status_code=404, detail="Tanlangan ovoz namunasi topilmadi.")
        candidate = VOICES_DIR / v_entry["filename"]
        if not candidate.exists():
            raise HTTPException(status_code=404, detail="Ovoz fayli mavjud emas.")
        reference_path = candidate
        voice_name = v_entry["name"]

    try:
        duration = probe_duration(raw_video_path)
    except Exception:
        duration = 10.0

    segments = []
    if srt_file:
        srt_bytes = await srt_file.read()
        srt_text = srt_bytes.decode("utf-8", errors="ignore")
        segments = parse_srt(srt_text)
    elif segments_json:
        try:
            parsed = json.loads(segments_json)
            if isinstance(parsed, list):
                segments = [{"start": float(s["start"]), "end": float(s["end"]), "text": str(s["text"])} for s in parsed]
            elif isinstance(parsed, dict) and "segments" in parsed:
                segments = [{"start": float(s["start"]), "end": float(s["end"]), "text": str(s["text"])} for s in parsed["segments"]]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Xato segments_json formati: {e}")
    elif text:
        text = text.strip()
        if text:
            segments = [{"start": 0.0, "end": max(duration, 3.0), "text": text}]

    if not segments:
        raise HTTPException(status_code=400, detail="Dublyaj uchun matn yoki segmentlar (SRT / JSON) ko'rsatilishi shart.")

    try:
        res = dub_video(
            video_path=raw_video_path,
            segments=segments,
            engine=engine,
            reference_audio_path=reference_path,
            out_path=out_path,
            keep_original_volume=keep_original_volume,
            fit_mode=fit_mode,
        )
    except Exception as exc:
        logger.exception("Dubbing failed")
        raise HTTPException(status_code=500, detail=f"Video dublyaj qilinishida xatolik: {exc}") from exc
    finally:
        raw_video_path.unlink(missing_ok=True)

    entry = {
        "id": item_id,
        "filename": out_path.name,
        "duration": res["duration"],
        "segments": res["segments"],
        "engine": res["engine"],
        "voice_id": voice_id,
        "voice_name": voice_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    history = _read_json(DUB_META_FILE)
    history.insert(0, entry)
    _write_json(DUB_META_FILE, history[:50])

    return {"item": entry}


@app.get("/api/dub/history")
def get_dub_history():
    history = _read_json(DUB_META_FILE)
    existing = [h for h in history if (DUB_DIR / h["filename"]).exists()]
    if len(existing) != len(history):
        _write_json(DUB_META_FILE, existing)
    return {"history": existing}


@app.get("/api/dub/{filename}")
def get_dubbed_video(filename: str):
    safe_name = Path(filename).name
    path = DUB_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dublyaj qilingan video topilmadi.")
    return FileResponse(path, media_type="video/mp4", filename=safe_name)


import time as _time

_last_git_pull_ts = 0.0
_last_activity_ts = _time.monotonic()


@app.get("/api/idle")
def get_idle_status():
    return {"idle_seconds": round(_time.monotonic() - _last_activity_ts, 1)}


@app.middleware("http")
async def no_cache_and_sync_middleware(request, call_next):
    global _last_git_pull_ts, _last_activity_ts
    if request.url.path not in ("/api/idle", "/api/health"):
        _last_activity_ts = _time.monotonic()

    if (
        request.method == "GET"
        and request.url.path in ("/", "/index.html")
        and os.getenv("AUTO_GIT_PULL", "0") == "1"
    ):
        now = _time.monotonic()
        if now - _last_git_pull_ts > 10.0:
            _last_git_pull_ts = now
            try:
                subprocess.run(
                    ["git", "-C", str(BASE_DIR), "pull", "--ff-only"],
                    capture_output=True,
                    timeout=4,
                )
            except Exception:
                pass

    response = await call_next(request)
    if request.url.path in ("/", "/index.html", "/app.js", "/styles.css"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
