# Colab'da ishga tushirish

1. [Notebook'ni oching](https://colab.research.google.com/github/MrAguss/uzbek-voice-cloner/blob/main/notebooks/uzbek_voice_cloner_colab.ipynb) (Google akkauntingiz bilan kiring).
2. `Runtime → Change runtime type → T4 GPU → Save`.
3. `Runtime → Run all`. O'rnatish ~5 daqiqa, birinchi marta model yuklanishi ham vaqt oladi.
4. 4-katakchada `🚀 Veb-studiya havolasi: https://xxxx.trycloudflare.com` chiqadi — uni oching.
5. 5-katakchani to'xtatmang (sessiyani tirik saqlaydi). Ishingiz tugagach, 6-katakcha `storage/` papkasini zip qilib yuklab beradi.

## Muammolar

- **GPU topilmadi:** 1-katakcha xabar beradi; T4 tanlanganini tekshiring (bepul limit tugagan bo'lishi mumkin).
- **Havola chiqmadi:** «4-zaxira» katakchasini ishga tushiring (pycloudflared, so'ng localtunnel).
- **pip ziddiyat ogohlantirishlari:** server alohida jarayonda ishlaydi, odatda zarar qilmaydi. Server ishga tushmasa, `/content/server.log` ni o'qing.
- Notebook qayta ishga tushirilsa, repo `git pull` qilinadi va eski server to'xtatiladi.
- Faqat ruxsat berilgan ovozlarni klonlang.
