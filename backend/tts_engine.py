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
import random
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
MAX_CHUNK_CHARS = int(os.getenv("TTS_MAX_CHUNK_CHARS", "90"))
CHUNK_PAUSE_SEC = 0.15
DEFAULT_TEMPERATURE = 0.8
# TRAINING.md / inference.py: repetition_penalty < 2.0 triggers AlignmentStreamAnalyzer early-EOS truncation.
DEFAULT_REPETITION_PENALTY = 2.0
DEFAULT_MIN_P = 0.05
DEFAULT_TOP_P = 1.0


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
    """O'zbek lotin matnini Chatterbox grapheme tokenizer uchun tozalaydi."""
    if not text:
        return ""
    # Turli apostrof / oʻ / gʻ belgilarini standart ASCII apostrofga keltirish
    text = re.sub(r"[‘’ʻʼ`´ˈ′]", "'", text)
    # Qo'shtirnoq va tirelarni standartlashtirish
    text = re.sub(r"[“”«»]", '"', text)
    text = re.sub(r"[—–]", "-", text)
    # Tinish belgisidan keyin bo'shliq tushib qolgan bo'lsa qo'shish (masalan: "yaratildi.Qachon", "deppan.Darsda")
    # Raqamlar orasidagi nuqta/vergulga (3.14, 10,5) tegmaydi.
    text = re.sub(r"([.!?,;:…])(?=[^\W\d_])", r"\1 ", text)
    # Tinish belgisidan oldingi ortiqcha bo'shliqlarni olib tashlash
    text = re.sub(r"\s+([.!?,;:…])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _pack_parts(parts: List[str], max_chars: int, hard_split: bool = False) -> List[str]:
    """Bo'laklarni hech bir so'zni tashlab ketmasdan max_chars ichida yig'adi."""
    packed: List[str] = []
    cur = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if cur:
                packed.append(cur)
                cur = ""
            if hard_split:
                for idx in range(0, len(part), max_chars):
                    packed.append(part[idx : idx + max_chars])
            else:
                packed.append(part)
            continue
        candidate = f"{cur} {part}" if cur else part
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                packed.append(cur)
            cur = part
    if cur:
        packed.append(cur)
    return packed


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Matnni gaplarga, uzun gaplarni esa vergul/bo'shliq bo'yicha <=90 belgili bo'laklarga ajratadi.

    Har bir gap alohida saqlanadi va birorta ham so'z tashlab ketilmaydi.
    """
    text = _normalize_uzbek_text(text)
    if not text:
        return []

    max_chars = max(20, int(max_chars))
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?…])\s+|(?<=[.!?…])(?=[\"'»”)])", text)
        if s.strip()
    ]

    chunks: List[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue

        # Uzun gap: avval vergul / nuqta-vergul / ikki nuqta / tire bo'yicha
        clause_parts = [
            p.strip()
            for p in re.split(r"(?<=[,;:])\s+|\s+-\s+", sent)
            if p.strip()
        ]
        packed_clauses = _pack_parts(clause_parts, max_chars, hard_split=False)
        for part in packed_clauses:
            if len(part) <= max_chars:
                chunks.append(part)
            else:
                chunks.extend(_pack_parts(part.split(), max_chars, hard_split=True))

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


def _trim_silence(
    arr,
    sr: int,
    frame_ms: float = 20.0,
    rms_floor: float = 0.0035,
    rel_thresh: float = 0.015,
    keep_lead_sec: float = 0.025,
    keep_trail_sec: float = 0.14,
):
    """Yumshoq undoshlarni (s, sh, h, t, k, r) kesmasdan boshi va oxiridagi ortiqcha sukunatni qirqadi."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr

    # DC offset'ni olib tashlash (bo'lak chegaralarida chertish bo'lmasligi uchun)
    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-6:
        return arr

    frame_len = max(1, int(sr * (frame_ms / 1000.0)))
    hop = max(1, frame_len // 2)
    if arr.size <= frame_len:
        return arr

    thresh = min(0.008, max(rms_floor, peak * rel_thresh))
    n_frames = 1 + (arr.size - frame_len) // hop
    active: List[int] = []
    for idx in range(n_frames):
        start_i = idx * hop
        frame = arr[start_i : start_i + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms > thresh:
            active.append(idx)

    if not active:
        return arr

    start = max(0, active[0] * hop - int(sr * keep_lead_sec))
    end = min(arr.size, active[-1] * hop + frame_len + int(sr * keep_trail_sec))
    return arr[start:end]


def _trim_trailing_silence(arr, sr: int, thresh: float = 0.0035, keep_sec: float = 0.14):
    """Orqaga moslik uchun wrapper."""
    return _trim_silence(arr, sr, rms_floor=thresh, keep_trail_sec=keep_sec)


def _apply_edge_fades(arr, sr: int, fade_in_ms: float = 10.0, fade_out_ms: float = 15.0):
    """Bo'lak boshi va oxiriga yumshoq kosinus fade qo'llaydi (chertish/shovqinsiz ulash uchun)."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32).copy()
    if arr.size < 4:
        return arr

    n_in = min(int(sr * (fade_in_ms / 1000.0)), arr.size // 4)
    n_out = min(int(sr * (fade_out_ms / 1000.0)), arr.size // 4)
    if n_in > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_in, dtype=np.float32)))
        arr[:n_in] *= ramp_in
    if n_out > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n_out, dtype=np.float32)))
        arr[-n_out:] *= ramp_out
    return arr


def _normalize_peak(arr, target_peak: float = 0.891, max_gain: float = 4.0):
    """Yakuniy audio balandligini -1 dBFS (0.891) darajasiga me'yorlashtiradi."""
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return arr
    gain = min(max_gain, target_peak / peak)
    return np.clip(arr * gain, -1.0, 1.0)


def _set_seed(seed: int, torch_mod) -> None:
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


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
        """Bazaviy ChatterboxTTS + Uzbek merged T3 (vocab 2454) + 2454-token tokenizer.

        Abduqayum/uzbek-tts-natural-speech-chatterbox/inference.py::load_engine bilan mos.
        """
        from chatterbox.models.t3 import T3
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import EnTokenizer
        from chatterbox.tts import ChatterboxTTS
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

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

        # 1. Bazaviy dvigatel (s3gen, ve, conds) — avval CPU'ga yuklab VRAM tejaymiz
        model = ChatterboxTTS.from_pretrained(device="cpu")

        # 2. Yangi T3 (2454 vocab) — bazaviy hp konfiguratsiyasini saqlab qolamiz
        hp = getattr(model.t3, "hp", None)
        if hp is not None:
            hp.text_tokens_dict_size = UZBEK_VOCAB_SIZE
        else:
            hp = T3Config(text_tokens_dict_size=UZBEK_VOCAB_SIZE)
        new_t3 = T3(hp=hp)

        # 3. Merged og'irliklar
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

        # 4. Almashtirish va qurilmaga ko'chirish
        old_t3 = model.t3
        model.t3 = new_t3.to(device).eval()
        del old_t3
        model.s3gen.to(device).eval()
        model.ve.to(device).eval()
        if getattr(model, "conds", None) is not None:
            model.conds = model.conds.to(device)
        model.device = device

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
        temperature: float = DEFAULT_TEMPERATURE,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        min_p: float = DEFAULT_MIN_P,
        top_p: float = DEFAULT_TOP_P,
        seed: Optional[int] = 42,
    ) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("Matn bo'sh bo'lishi mumkin emas.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        exaggeration = float(max(0.0, min(1.0, exaggeration)))
        cfg_weight = float(max(0.0, min(1.0, cfg_weight)))
        temperature = float(max(0.1, min(1.5, temperature)))
        repetition_penalty = float(max(1.0, repetition_penalty))

        if self.status.mode == "chatterbox" and self.model is not None:
            return self._synthesize_chatterbox(
                text,
                output_path,
                reference_audio_path,
                exaggeration,
                cfg_weight,
                temperature,
                repetition_penalty,
                min_p,
                top_p,
                seed,
            )
        return self._synthesize_demo(text=text, output_path=output_path, exaggeration=exaggeration)

    def _synthesize_chatterbox(
        self,
        text,
        output_path,
        reference_audio_path,
        exaggeration,
        cfg_weight,
        temperature,
        repetition_penalty,
        min_p=DEFAULT_MIN_P,
        top_p=DEFAULT_TOP_P,
        seed: Optional[int] = 42,
    ) -> dict:
        import numpy as np

        ref: Optional[Path] = None
        if reference_audio_path and Path(reference_audio_path).exists():
            ref = Path(reference_audio_path)
        elif self.default_reference and self.default_reference.exists():
            ref = self.default_reference

        chunks = split_text(text)
        if not chunks:
            raise ValueError("Matn bo'sh bo'lishi mumkin emas.")

        sr = int(getattr(self.model, "sr", 24000))
        pause = np.zeros(int(sr * CHUNK_PAUSE_SEC), dtype=np.float32)
        parts = []

        with self._lock:
            for i, chunk in enumerate(chunks):
                if ref is None and getattr(self.model, "conds", None) is None:
                    raise RuntimeError("Ovoz namunasi kerak (standart ovoz mavjud emas).")

                base_kwargs = dict(
                    exaggeration=exaggeration,
                    cfg_weight=cfg_weight,
                    temperature=float(temperature),
                    repetition_penalty=float(repetition_penalty),
                    min_p=float(min_p),
                    top_p=float(top_p),
                )
                if ref is not None and i == 0:
                    base_kwargs["audio_prompt_path"] = str(ref)  # keyingi bo'laklar conds'ni qayta ishlatadi

                arr = self._generate_chunk(chunk, base_kwargs, sr, seed=(seed + i if seed is not None else None))

                # Agar early-EOS sababli juda qisqa/bo'sh audio chiqsa, yuqoriroq repetition_penalty bilan 1 marta qayta urinamiz
                if arr.size < int(sr * 0.12) and len(chunk) >= 8:
                    retry_kwargs = dict(base_kwargs)
                    retry_kwargs.pop("audio_prompt_path", None)
                    retry_kwargs["repetition_penalty"] = max(float(repetition_penalty), 2.0) + 0.2
                    retry_arr = self._generate_chunk(
                        chunk, retry_kwargs, sr, seed=(seed + i + 1000 if seed is not None else None)
                    )
                    if retry_arr.size > arr.size:
                        arr = retry_arr

                arr = _trim_silence(arr, sr)
                arr = _apply_edge_fades(arr, sr)
                if arr.size:
                    if parts:
                        parts.append(pause)
                    parts.append(arr)
            self._free_memory()

        if not parts:
            raise RuntimeError("Model bo'sh audio qaytardi.")
        full = _normalize_peak(np.concatenate(parts))
        _write_wav_mono16(output_path, full, sr)
        return {
            "sample_rate": sr,
            "duration": round(full.size / sr, 2),
            "engine": "chatterbox" if self.status.variant == "uzbek" else "chatterbox-base",
            "chunks": len(chunks),
        }

    def _generate_chunk(self, chunk: str, kwargs: dict, sr: int, seed: Optional[int]):
        import numpy as np

        if seed is not None and self.torch is not None:
            _set_seed(seed, self.torch)
        with self.torch.no_grad():
            wav = self.model.generate(chunk, **kwargs)
        if isinstance(wav, tuple):
            wav = wav[0]
        return wav.squeeze().detach().cpu().numpy().astype(np.float32)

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
