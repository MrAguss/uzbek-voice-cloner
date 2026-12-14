# Uzbek Voice Cloner 🎙️🇺🇿

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MrAguss/uzbek-voice-cloner/blob/init-uzbek-voice-cloner/notebooks/uzbek_voice_cloner_colab.ipynb)
[![Kaggle GPU](https://img.shields.io/badge/Kaggle-30h%2Fhafta%20Bepul%20GPU-20BEFF?logo=kaggle&logoColor=white)](https://github.com/MrAguss/uzbek-voice-cloner/blob/init-uzbek-voice-cloner/notebooks/uzbek_voice_cloner_kaggle.ipynb)

O'zbek tili uchun ochiq kodli **zero-shot ovoz klonlash**, **matndan nutq (TTS)** va **video dublyaj** studiyasi, shuningdek Telegram boti.

## Imkoniyatlar

- 🗣️ **Ovoz klonlash:** 10–15 soniyalik toza namunadan ovozingizni klonlaydi (fayl yuklash yoki mikrofondan yozish).
- 📝 **O'zbekcha TTS:** uzun matnlar avtomatik bo'laklanib, bitta audioga birlashtiriladi (WAV va 192kbps MP3 yuklab olish).
- 🎬 **Video dublyaj:** videoni o'zbekcha matn/SRT bo'yicha klonlangan ovozda dublyaj qiladi.
- 🤖 **Telegram bot:** ovozli xabar yuboring, keyin matn yozing — bot shu ovozda javob beradi.
- 🌐 **Veb-studiya:** FastAPI + oddiy HTML/CSS/JS (ovozlar kutubxonasi, tarix, pleyer).
- ☁️ **Bepul GPU:** Google Colab (Google Drive doimiy saqlash + model keshi) va zaxira sifatida Kaggle (haftasiga 30 soat bepul T4 x2 GPU).

**Model:** [`Abduqayum/uzbek-tts-natural-speech-chatterbox`](https://huggingface.co/Abduqayum/uzbek-tts-natural-speech-chatterbox) (Chatterbox TTS asosida). Yuklab bo'lmasa, tizim asosiy Chatterbox modeliga, u ham bo'lmasa **Demo rejim**ga o'tadi (haqiqiy ovoz emas, faqat interfeysni sinash uchun).

## Tezkor boshlash (lokal)

```bash
git clone https://github.com/MrAguss/uzbek-voice-cloner.git
cd uzbek-voice-cloner
python3 -m venv .venv && source .venv/bin/activate

# Demo rejim (GPU shart emas, faqat interfeysni sinash uchun):
pip install -r requirements.txt
TTS_MODE=demo uvicorn backend.app:app --host 0.0.0.0 --port 8000

# Haqiqiy klonlash (NVIDIA GPU, 6–8 GB+ VRAM, ffmpeg kerak):
sudo apt-get install -y ffmpeg
pip install -r requirements-gpu.txt
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

Brauzerda oching: <http://localhost:8000>. Docker uchun `Dockerfile` mavjud.

## 1-variant: Google Colab (Asosiy — Bepul T4 GPU + Google Drive)

1. Yuqoridagi **Open in Colab** tugmasini bosing va sahifani brauzerga **Bookmark** qilib saqlang.
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all` (`▶ Выполнить все`) bosing va Google Drive ruxsatini tasdiqlang (ovozlar, audiolar va model keshi saqlanib qoladi).
4. 4-katakchada chiqqan **🚀 Uzbek Voice Cloner Studiyasini Ochish** tugmasini bosing.

Batafsil: [docs/COLAB.md](docs/COLAB.md).

## 2-variant: Kaggle (Zaxira — Haftasiga 30 soat bepul T4 x2 GPU)

Colab limiti tugaganda [`notebooks/uzbek_voice_cloner_kaggle.ipynb`](notebooks/uzbek_voice_cloner_kaggle.ipynb) dan foydalaning. Batafsil yo'riqnoma: [docs/KAGGLE.md](docs/KAGGLE.md).

## Video dublyaj

Klonlangan ovozda videoni dublyaj qilish: veb-studiyadagi «Video dublyaj» bo'limi, `POST /api/dub` yoki buyruq satri (`python -m dubbing.cli --video in.mp4 --voice storage/voices/<id>.wav --srt subs.srt --out out.mp4`). To'liq ish jarayoni: [docs/DUBBING.md](docs/DUBBING.md). Dublyaj uchun `ffmpeg` kerak. Matnni (tarjimani) o'zingiz yozasiz — avtomatik transkripsiya yo'q.

## Telegram bot

```bash
export TELEGRAM_BOT_TOKEN="@BotFather bergan token"
python -m bot.telegram_bot
```

Botga 6–15 soniyalik ovozli xabar yuboring, so'ng o'zbekcha matn yozing. `/reset` saqlangan ovozni o'chiradi. Bot ham GPU talab qiladi (Colab'da ham ishga tushirish mumkin).

## Cheklovlar (halol ma'lumot)

- **Haqiqiy sifat uchun GPU kerak.** CPU'da faqat Demo rejim ishlaydi.
- Zero-shot klonlash taxminan **~80% o'xshashlik** beradi (10–15 soniyalik toza, shovqinsiz namuna bilan). Yuqoriroq o'xshashlik uchun modelni o'z ovozingizda **fine-tune** qilish kerak.
- Talaffuz, urg'u va uzun gaplarda xatolar bo'lishi mumkin; natijani eshitib tekshiring.
- Colab bepul tarifida sessiya cheklangan va uzilishi mumkin; `trycloudflare` havolasi har safar o'zgaradi.
- Dublyajda nutq tezligi ~0.7–1.6× oralig'ida moslashtiriladi; juda qisqa vaqt oralig'iga uzun matn sig'masligi mumkin.

## ⚠️ Etika va rozilik

Faqat **o'zingizning** yoki **yozma rozilik olingan** odamning ovozini klonlang. Boshqalarni aldash, firibgarlik, shaxsni taqlid qilish yoki dezinformatsiya uchun ishlatish taqiqlanadi. Sun'iy yaratilgan audioni e'lon qilganda uning sintetik ekanini belgilang. Foydalanish uchun javobgarlik foydalanuvchida.

## Loyiha tuzilmasi

```
backend/     FastAPI + TTS engine + dublyaj
frontend/    veb-studiya
dubbing/     dublyaj CLI
bot/         Telegram bot
notebooks/   Colab notebook
docs/        COLAB.md, DUBBING.md
```
