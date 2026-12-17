# AI Ekip Toplantısı

En fazla 4 yapay zekadan (Gemini, Claude, OpenAI, Groq, Ollama / özel uç nokta) bir ekip kurup onlarla **Zoom benzeri, sesli ve görüntülü** toplantı yapmanı sağlayan Windows masaüstü uygulaması. Python sunucusu + pywebview (WebView2) penceresi.

![Toplantı ekranı](docs/ekran-toplanti.png)

> Ekran görüntülerinde kamera, paylaşılan ekran ve asistan resimleri bulanıklaştırılmıştır.

## Özellikler

- **Ekip kurulumu:** 4 API anahtarı, gerçek doğrulama ve model listesi; her asistana isim, rol, ton, davranış ve özel şartlar ("bütçe" geçince X cevap versin gibi).
- **Hazır ekip şablonları:** Yazılım ekibi, pazarlama, beyin fırtınası, mülakat provası, girişim sunumu, ders çalışma grubu.
- **Sesli konuşma:** Her asistana farklı doğal ses (Gemini / OpenAI) ya da ücretsiz sistem sesi; mikrofonla konuşma (M tuşu), otomatik yazıya dökme.
- **Akışlı cevap:** Asistan ilk cümle hazır olur olmaz konuşmaya başlar.
- **Söze girme (barge-in):** Asistan konuşurken konuşursan susar ve seni dinler.
- **Yapay zekalar arası tartışma**, **moderatör** asistan (yönetir, özetler, oylama yapar) ve **el kaldırma / söz sırası** (✋, 1-4 tuşları).
- **Özel mesaj:** Sadece seçtiğin asistan görür ve cevaplar.
- **Kamera ve ekran paylaşımı:** Asistanlar kamerandaki görüntüyü ve ekranını görüp yorumlar.
- **Dosya ve belge paylaşımı:** PDF, Word, PowerPoint, metin/kod dosyaları ve resimler (sürükle-bırak).
- **Kayıtlı toplantılar:** Her toplantı kaydedilir, sonra kaldığın yerden devam edilir.
- **Kalıcı hafıza:** Asistanlar seninle ve projelerinle ilgili kalıcı bilgileri hatırlar.
- **Asistan resimleri:** `avatarlar/` klasörüne koyduğun ya da uygulamadan eklediğin resimler, ses seçimi gibi seçilir.
- **Hızlı mod**, **kullanım / kota / maliyet göstergesi**, **klavye kısayolları** (`?`).

![Kısayollar](docs/ekran-kisayollar.png)

## Kurulum ve çalıştırma

1. [Python 3.10+](https://www.python.org/downloads/) kurulu olsun (Windows 10/11, WebView2 hazır gelir).
2. `baslat.bat` dosyasına çift tıkla. İlk açılışta sanal ortamı kurar ve paketleri yükler, sonra uygulama penceresini açar.

Elle çalıştırmak için:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py
```

Anahtar olmadan denemek için ilk sekmede **"Demo anahtarlarla doldur"** butonunu kullan (sahte mod, API çağrısı yapmaz).

![API anahtarları](docs/ekran-api.png)

## Gizlilik ve güvenlik

- API anahtarları **sadece senin bilgisayarında**, `data/config.json` dosyasında düz metin olarak durur. `data/` klasörü `.gitignore` ile depoya hiç eklenmez; bu dosyayı kimseyle paylaşma.
- Sunucu yalnızca `127.0.0.1` adresini dinler, dışarıdan erişilemez.
- Kamera karesi, paylaşılan ekran ve belgeler, cevap üretilirken seçtiğin yapay zeka sağlayıcısına gönderilir.

## Dosyalar

| Dosya | Görev |
|---|---|
| `app.py` | HTTP sunucusu, toplantı mantığı, masaüstü penceresi |
| `providers.py` | Claude / OpenAI / Gemini / Groq bağlantıları, ses, ses tanıma, kota ve kullanım takibi |
| `extras.py` | Belge okuma ve kalıcı hafıza |
| `static/index.html` | Arayüz |
| `baslat.bat` | Tek tıkla kurulum ve başlatma |
