"""O'zbek ovoz klonlash dvigateli.

Haqiqiy model: ``Abduqayum/uzbek-tts-natural-speech-chatterbox`` — ResembleAI/chatterbox
(Standard, non-Turbo) ning LoRA bilan fine-tune qilingan va merge qilingan T3 og'irliklari.

Model kartasiga ko'ra:
  * ``t3_finetuned_merged.safetensors`` — mustaqil T3 (speech-token AR model), vocab = 2454
    (multilingual grapheme tokenizer, ``tokenizer.json``);
  * ``s3gen`` va ``ve`` og'irliklari yuklanmagan — ular bazaviy ResembleAI/chatterbox'dan olinadi;
  * ``reference_voice.wav`` — o'qitilgan spikerning standart namunasi.

Yuklash yo'li (gokhaneraslan/chatterbox-finetuning ``inference.py::load_finetuned_engine_full``
bilan bir xil mantiq):
  1. bazaviy ``ChatterboxTTS`` (s3gen, ve, conds) ni yuklash;
  2. ``T3Config(text_tokens_dict_size=2454)`` bilan yangi T3 yaratish;
  3. merged safetensors'ni (prefikslarni olib tashlab) yuklash;
  4. tokenizer'ni 2454-tokenli ``tokenizer.json`` ga almashtirish.

Zaxira zanjiri: Uzbek T3  ->  bazaviy ChatterboxTTS (ingliz)  ->  demo rejim.
"""

from __future__ import annotations

import logging
import math
import os
import re
import struct
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("uzbek_voice_cloner.tts")

DEFAULT_MODEL_REPO = os.getenv(
    "UZBEK_TTS_MODEL", "Abduqayum/uzbek-tts-natural-speech-chatterbox"
)
BASE_MODEL_REPO = "ResembleAI/chatterbox"
UZBEK_T3_FILENAME = os.getenv("UZBEK_T3_FILENAME", "t3_finetuned_merged.safetensors")
UZBEK_VOCAB_SIZE = 2454
MAX_CHUNK_CHARS = int(os.getenv("TTS_MAX_CHUNK_CHARS", "110"))
CHUNK_PAUSE_SEC = 0.14


@dataclass
class EngineStatus:
    mode: str  # "chatterbox" | "demo"
    device: str
    model_id: str
    cuda_available: bool
    gpu_name: Optional[str] = None
    ready: bool = True
    message: str = ""
    variant: str = ""  # "uzbek" | "base" | "demo"


def _normalize_uzbek_text(text: str) -> str:
    # Turli apostrof belgilarini standart ASCII apostrofga keltirish
    text = re.sub(r"[‘’ʼ`´]", "'", text)
    return re.sub(r"\s+", " ", text).strip()


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Matnni gaplarga, so'ng vergul/bo'shliq bo'yicha kichik bo'laklarga (<=110 belgi) ajratadi.

    Chatterbox T3 uzun (>120 belgi) bo'laklarda o'rtadagi so'zlarni tashlab ketishi mumkin,
    shuning uchun matn qisqa bo'laklarda ketma-ket sintez qilinib birlashtiriladi.
    """
    text = _normalize_uzbek_text(text)
    if not text:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?…;:])\s+|(?<=[.!?…])(?=[\"'»”)])", text) if s.strip()]

    pieces: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            pieces.append(sent)
            continue
        # uzun gap: vergul/tire bo'yicha, keyin bo'shliq bo'yicha
        sub = [p.strip() for p in re.split(r"(?<=[,])\s+|\s+[—–-]\s+", sent) if p.strip()]
        buf = ""
        for part in sub:
            while len(part) > max_chars:
                cut = part.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.append(part[:cut].strip())
                part = part[cut:].strip()
            if buf and len(buf) + 1 + len(part) > max_chars:
                pieces.append(buf)
                buf = part
            else:
                buf = f"{buf} {part}".strip()
        if buf:
            pieces.append(buf)

    # faqat juda qisqa (<25 belgi) bo'laklarni qo'shnisi bilan birlashtirish
    chunks: List[str] = []
    for p in pieces:
        if chunks and (len(chunks[-1]) < 25 or len(p) < 18) and len(chunks[-1]) + 1 + len(p) <= max_chars:
            chunks[-1] = f"{chunks[-1]} {p}"
        else:
            chunks.append(p)
    return chunks


def _write_wav_mono16(path: Path, samples, sample_rate: int) -> None:
    """float32 (-1..1) massivni 16-bit mono WAV qilib yozadi (torchaudio/ffmpeg'ga bog'liq emas)."""
    import numpy as np

    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _trim_trailing_silence(arr, sr: int, thresh: float = 0.01, keep_sec: float = 0.12):
    import numpy as np

    if arr.size == 0:
        return arr
    idx = np.where(np.abs(arr) > thresh)[0]
    if idx.size == 0:
        return arr
    end = min(arr.size, int(idx[-1]) + int(sr * keep_sec))
    return arr[:end]


class UzbekVoiceEngine:
    """
    O'zbek tili uchun zero-shot ovoz klonlash dvigateli.
    - TTS_MODE=auto (default): Uzbek T3 -> bazaviy Chatterbox -> demo.
    - TTS_MODE=chatterbox: faqat haqiqiy model (xatoda RuntimeError).
    - TTS_MODE=demo: sintetik demo ovoz (GPU/model talab qilinmaydi).
    """

    def __init__(self, mode: Optional[str] = None) -> None:
        requested_mode = (mode or os.getenv("TTS_MODE", "auto")).lower().strip()
        self.model = None
        self.torch = None
        self.default_reference: Optional[Path] = None
        # Modelga bir vaqtda faqat bitta so'rov kirishi kerak (GPU xotira + conds holati).
        self._lock = threading.Lock()
        self.status = self._init_engine(requested_mode)

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _demo_status(message: str) -> EngineStatus:
        return EngineStatus(
            mode="demo",
            device="cpu",
            model_id="demo-synthesizer",
            cuda_available=False,
            message=message,
            variant="demo",
        )

    def _init_engine(self, requested_mode: str) -> EngineStatus:
        if requested_mode == "demo":
            return self._demo_status(
                "Demo rejim faol (TTS_MODE=demo). Haqiqiy klonlash uchun GPU muhitida chatterbox-tts o'rnating."
            )

        try:
            import torch
            from chatterbox.tts import ChatterboxTTS  # noqa: F401  (mavjudligini tekshirish)
        except ImportError as exc:
            if requested_mode == "chatterbox":
                raise RuntimeError(
                    "chatterbox-tts yoki torch o'rnatilmagan. `pip install -r requirements-gpu.txt` bajaring."
                ) from exc
            logger.warning("Chatterbox dependencies not found (%s); demo mode.", exc)
            return self._demo_status("Demo rejim (chatterbox-tts o'rnatilmagan). Haqiqiy klonlash uchun GPU muhitida ishga tushiring.")

        self.torch = torch
        cuda_ok = torch.cuda.is_available()
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        device = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None

        if device == "cpu" and requested_mode == "auto" and os.getenv("TTS_ALLOW_CPU", "0") != "1":
            logger.warning("GPU topilmadi: CPU'da Chatterbox juda sekin. Demo rejim (TTS_ALLOW_CPU=1 bilan majburlash mumkin).")
            return self._demo_status("Demo rejim (GPU topilmadi). CPU'da ishlatish uchun TTS_ALLOW_CPU=1 qo'ying.")

        errors: List[str] = []
        # 1) Uzbek fine-tuned T3
        try:
            self.model = self._load_uzbek(device)
            return EngineStatus(
                mode="chatterbox", device=device, model_id=DEFAULT_MODEL_REPO,
                cuda_available=cuda_ok, gpu_name=gpu_name, ready=True,
                message=f"Uzbek Chatterbox TTS tayyor ({device.upper()}).", variant="uzbek",
            )
        except Exception as exc:
            logger.exception("Uzbek T3 yuklanmadi: %s", exc)
            errors.append(f"uzbek: {exc}")
            self.model = None
            self._free_memory()

        # 2) Bazaviy Chatterbox (ingliz tili)
        try:
            from chatterbox.tts import ChatterboxTTS

            self.model = ChatterboxTTS.from_pretrained(device=device)
            return EngineStatus(
                mode="chatterbox", device=device, model_id=BASE_MODEL_REPO,
                cuda_available=cuda_ok, gpu_name=gpu_name, ready=True,
                message=f"Diqqat: O'zbek T3 yuklanmadi, bazaviy Chatterbox (ingliz) ishlayapti. Sabab: {errors[-1][:200]}",
                variant="base",
            )
        except Exception as exc:
            logger.exception("Bazaviy Chatterbox yuklanmadi: %s", exc)
            errors.append(f"base: {exc}")
            self.model = None
            self._free_memory()

        if requested_mode == "chatterbox":
            raise RuntimeError("Model yuklanmadi: " + " | ".join(errors))
        return self._demo_status(f"Demo rejim (model yuklanmadi: {' | '.join(errors)[:300]})")

    def _free_memory(self) -> None:
        try:
            import gc

            gc.collect()
            if self.torch is not None and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    def _load_uzbek(self, device: str):
        """Bazaviy ChatterboxTTS + Uzbek merged T3 (vocab 2454) + 2454-token tokenizer."""
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import EnTokenizer
        from chatterbox.tts import ChatterboxTTS
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        torch = self.torch
        logger.info("Uzbek Chatterbox yuklanmoqda (%s) device=%s ...", DEFAULT_MODEL_REPO, device)

        t3_file = hf_hub_download(DEFAULT_MODEL_REPO, UZBEK_T3_FILENAME)
        try:
            tok_file = hf_hub_download(DEFAULT_MODEL_REPO, "tokenizer.json")
        except Exception:
            logger.warning("tokenizer.json model repo'sida yo'q; ResembleAI/chatterbox grapheme_mtl tokenizer'i ishlatiladi.")
            tok_file = hf_hub_download(BASE_MODEL_REPO, "grapheme_mtl_merged_expanded_v1.json")
        try:
            ref_file = hf_hub_download(DEFAULT_MODEL_REPO, "reference_voice.wav")
            self.default_reference = Path(ref_file)
        except Exception:
            self.default_reference = None

        # 1. bazaviy dvigatel (s3gen, ve, conds) — CPU'ga yuklab, keyin ko'chiramiz
        model = ChatterboxTTS.from_pretrained(device=device)

        # 2. yangi T3 (2454 vocab)
        hp = T3Config(text_tokens_dict_size=UZBEK_VOCAB_SIZE)
        new_t3 = T3(hp=hp)

        # 3. merged og'irliklar
        state = load_file(t3_file, device="cpu")
        if "model" in state:  # ba'zi checkpointlar o'ralgan bo'ladi
            state = state["model"][0]
        clean = {}
        for k, v in state.items():
            for prefix in ("module.", "model.", "t3."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            if not k.startswith(("s3gen.", "ve.", "tokenizer.")):
                clean[k] = v
        missing, unexpected = new_t3.load_state_dict(clean, strict=False)
        missing = [k for k in missing if "wte" not in k]
        if missing:
            raise RuntimeError(f"T3 og'irliklarida {len(missing)} ta kalit yetishmayapti: {missing[:5]}")
        if unexpected:
            logger.warning("T3: kutilmagan kalitlar (%d): %s", len(unexpected), unexpected[:5])
        if new_t3.text_emb.weight.shape[0] != UZBEK_VOCAB_SIZE:
            raise RuntimeError("T3 vocab o'lchami 2454 emas.")

        # 4. almashtirish
        old_t3 = model.t3
        model.t3 = new_t3.to(device).eval()
        del old_t3
        model.tokenizer = EnTokenizer(str(tok_file))
        tok_len = model.tokenizer.tokenizer.get_vocab_size()
        if tok_len != UZBEK_VOCAB_SIZE:
            raise RuntimeError(f"Tokenizer o'lchami {tok_len}, kutilgani {UZBEK_VOCAB_SIZE}.")
        self._free_memory()
        logger.info("Uzbek T3 (%d token) yuklandi: %s", UZBEK_VOCAB_SIZE, Path(t3_file).name)
        return model

    # ------------------------------------------------------------ synthesis
    def synthesize(
        self,
        text: str,
        output_path: Path,
        reference_audio_path: Optional[Path] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        temperature: float = 0.7,
        repetition_penalty: float = 1.2,
    ) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("Matn bo'sh bo'lishi mumkin emas.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        exaggeration = float(max(0.0, min(1.0, exaggeration)))
        cfg_weight = float(max(0.0, min(1.0, cfg_weight)))

        if self.status.mode == "chatterbox" and self.model is not None:
            return self._synthesize_chatterbox(
                text, output_path, reference_audio_path, exaggeration, cfg_weight, temperature, repetition_penalty
            )
        return self._synthesize_demo(text=text, output_path=output_path, exaggeration=exaggeration)

    def _synthesize_chatterbox(
        self, text, output_path, reference_audio_path, exaggeration, cfg_weight, temperature, repetition_penalty
    ) -> dict:
        import numpy as np

        ref: Optional[Path] = None
        if reference_audio_path and Path(reference_audio_path).exists():
            ref = Path(reference_audio_path)
        elif self.default_reference and self.default_reference.exists():
            ref = self.default_reference

        chunks = split_text(text)
        sr = int(getattr(self.model, "sr", 24000))
        pause = np.zeros(int(sr * CHUNK_PAUSE_SEC), dtype=np.float32)
        parts = []

        with self._lock:
            for i, chunk in enumerate(chunks):
                kwargs = dict(
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=float(temperature),
                    repetition_penalty=float(repetition_penalty),
                )
                if ref is not None and i == 0:
                    kwargs["audio_prompt_path"] = str(ref)  # keyingi bo'laklar conds'ni qayta ishlatadi
                elif ref is None and getattr(self.model, "conds", None) is None:
                    raise RuntimeError("Ovoz namunasi kerak (standart ovoz mavjud emas).")
                wav = self.model.generate(chunk, **kwargs)
                if isinstance(wav, tuple):
                    wav = wav[0]
                arr = wav.squeeze().detach().cpu().numpy().astype(np.float32)
                arr = _trim_trailing_silence(arr, sr)
                if arr.size:
                    if parts:
                        parts.append(pause)
                    parts.append(arr)
            self._free_memory()

        if not parts:
            raise RuntimeError("Model bo'sh audio qaytardi.")
        full = np.concatenate(parts)
        _write_wav_mono16(output_path, full, sr)
        return {
            "sample_rate": sr,
            "duration": round(full.size / sr, 2),
            "engine": "chatterbox" if self.status.variant == "uzbek" else "chatterbox-base",
            "chunks": len(chunks),
        }

    @staticmethod
    def _synthesize_demo(text: str, output_path: Path, exaggeration: float = 0.5) -> dict:
        sample_rate = 24000
        words = max(1, len(text.split()))
        duration = min(30.0, max(1.8, words * 0.42))
        total_samples = int(sample_rate * duration)

        syllable_rate = 3.6 + exaggeration * 1.4
        base_freq = 165.0 + (sum(ord(c) for c in text[:16]) % 55)

        frames = bytearray()
        for i in range(total_samples):
            t = i / sample_rate
            fade_in = min(1.0, t / 0.08)
            fade_out = min(1.0, (duration - t) / 0.12)
            syllable_env = 0.45 + 0.55 * max(0.0, math.sin(2 * math.pi * syllable_rate * t))
            pitch_mod = 1.0 + 0.06 * math.sin(2 * math.pi * 1.8 * t)

            f0 = base_freq * pitch_mod
            sig = (
                0.55 * math.sin(2 * math.pi * f0 * t)
                + 0.25 * math.sin(2 * math.pi * (f0 * 2.0) * t)
                + 0.12 * math.sin(2 * math.pi * (f0 * 3.0) * t)
            )
            sample_val = int(max(-1.0, min(1.0, sig * syllable_env * fade_in * fade_out * 0.35)) * 32767)
            frames.extend(struct.pack("<h", sample_val))

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(frames))

        return {"sample_rate": sample_rate, "duration": round(duration, 2), "engine": "demo", "chunks": 1}
