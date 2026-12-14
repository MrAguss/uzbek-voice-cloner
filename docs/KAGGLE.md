# Kaggle (haftasiga 30 soat bepul GPU) bo'yicha qo'llanma

Google Colab'ning kunlik bepul GPU limiti tugab qolganda, zaxira sifatida **Kaggle** (haftasiga **30 soat bepul `GPU T4 x2`**) dan foydalanishingiz mumkin.

## 1-bosqich: Notebook'ni Kaggle'da ochish
1. [kaggle.com](https://www.kaggle.com/) ga kiring (Internetni yoqish uchun Kaggle sozlamalarida telefon raqamingiz tasdiqlangan bo'lishi kerak).
2. Yuqori chapdagi **Create → New Notebook** ni bosing.
3. Menyudan **File → Import Notebook** → **GitHub** (yoki **Link**) ni tanlab, quyidagi havolani kiriting:
   ```
   https://github.com/MrAguss/uzbek-voice-cloner/blob/init-uzbek-voice-cloner/notebooks/uzbek_voice_cloner_kaggle.ipynb
   ```
   *(Yoki shu faylni yuklab olib, kompyuterdan Import qiling.)*

## 2-bosqich: GPU va Doimiy saqlashni yoqish
O'ng tomondagi **Notebook options (Settings)** panelida 3 ta narsani yoqing:
- **Accelerator:** `GPU T4 x2` (yoki `GPU P100`)
- **Internet:** `ON`
- **Persistence:** `Files only` *(shunda `/kaggle/working/uzbek-voice-cloner-storage` ichidagi barcha ovoz namunalaringiz va audiolaringiz keyingi safar ham saqlanib qoladi)*

## 3-bosqich: Ishga tushirish
1. Yuqoridagi **`Run All`** tugmasini bosing.
2. 4-katakcha ostida chiqqan **`🚀 Uzbek Voice Cloner Studiyasini Ochish (Kaggle)`** tugmasini (yoki `https://....trycloudflare.com` havolasini) bosing.
3. Shu Kaggle notebook'ini **Закладки (Bookmark)** qilib saqlab qo'ysangiz, keyingi safar faqat ochib **`Run All`** bosish kifoya!
