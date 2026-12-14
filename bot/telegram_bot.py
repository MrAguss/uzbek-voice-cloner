from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from backend.tts_engine import UzbekVoiceEngine

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("uzbek_voice_cloner.bot")

BOT_STORAGE = Path("storage/bot")
BOT_VOICES = BOT_STORAGE / "voices"
BOT_OUTPUTS = BOT_STORAGE / "outputs"
BOT_VOICES.mkdir(parents=True, exist_ok=True)
BOT_OUTPUTS.mkdir(parents=True, exist_ok=True)

engine = UzbekVoiceEngine()


def _convert_ogg_to_wav(src: Path, dst: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src
    proc = subprocess.run(
        [ffmpeg_bin, "-y", "-i", str(src), "-ac", "1", "-ar", "24000", str(dst)],
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and dst.exists():
        src.unlink(missing_ok=True)
        return dst
    return src


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    mode_label = (
        f"GPU/Chatterbox ({engine.status.device})"
        if engine.status.mode == "chatterbox"
        else "Demo rejim (CPU)"
    )
    await update.message.reply_text(
        "Salom! Men O'zbekcha Ovoz Klonlash botiman.\n\n"
        f"Holat: {mode_label}\n\n"
        "Qanday ishlaydi:\n"
        "1) Menga 6–15 soniyalik ovozli xabar (voice) yoki audio fayl yuboring.\n"
        "2) Keyin istalgan o'zbekcha matnni yozing — men uni sizning ovozingizda o'qib beraman!\n\n"
        "Standart ovozga qaytish uchun /reset buyrug'ini bosing."
    )


async def reset_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    voice_path = BOT_VOICES / f"user_{user_id}.wav"
    voice_path.unlink(missing_ok=True)
    await update.message.reply_text("Saqlangan ovozingiz o'chirildi. Endi standart ovoz ishlatiladi.")


async def handle_voice_or_audio(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    tg_file = None
    ext = ".ogg"

    if update.message.voice:
        tg_file = await update.message.voice.get_file()
        ext = ".ogg"
    elif update.message.audio:
        tg_file = await update.message.audio.get_file()
        ext = Path(update.message.audio.file_name or "sample.mp3").suffix or ".mp3"

    if not tg_file:
        return

    raw_path = BOT_VOICES / f"user_{user_id}_raw{ext}"
    wav_path = BOT_VOICES / f"user_{user_id}.wav"
    await tg_file.download_to_drive(custom_path=str(raw_path))
    final_path = _convert_ogg_to_wav(raw_path, wav_path)
    context.user_data["voice_path"] = str(final_path)

    await update.message.reply_text(
        "Ovoz namunangiz saqlandi! Endi o'zbekcha matn yuboring, men uni shu ovozda o'qib beraman."
    )


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (update.message.text or "").strip()
    if not text:
        return

    user_id = update.effective_user.id
    default_voice = BOT_VOICES / f"user_{user_id}.wav"
    ref_path = Path(context.user_data.get("voice_path", str(default_voice)))
    if not ref_path.exists():
        ref_path = None

    wait_msg = await update.message.reply_text("Audio tayyorlanmoqda, biroz kuting...")

    out_path = BOT_OUTPUTS / f"reply_{user_id}_{uuid.uuid4().hex[:8]}.wav"
    try:
        # Sinxron (og'ir) sintezni event loop'ni bloklamaslik uchun alohida oqimda ishlatamiz
        meta = await asyncio.to_thread(
            engine.synthesize,
            text=text,
            output_path=out_path,
            reference_audio_path=ref_path,
        )
        with out_path.open("rb") as audio_file:
            await update.message.reply_audio(
                audio=audio_file,
                caption=f"Tayyor ({meta['duration']}s | {meta['engine']})",
            )
    except Exception as exc:
        logger.exception("Bot synthesis error")
        await update.message.reply_text(f"Xatolik yuz berdi: {exc}")
    finally:
        await wait_msg.delete()
        out_path.unlink(missing_ok=True)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN muhit o'zgaruvchisi o'rnatilmagan!")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("reset", reset_cmd))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice_or_audio))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Telegram bot ishga tushdi...")
    app.run_polling()


if __name__ == "__main__":
    main()
