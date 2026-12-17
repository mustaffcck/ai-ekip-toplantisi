"""
Yapay zeka sağlayıcıları için ortak katman.

- Claude (Anthropic)  -> resmi `anthropic` SDK
- OpenAI, Groq, Gemini ve özel uç noktalar (Ollama, LM Studio vb.)
                       -> resmi `openai` SDK (OpenAI uyumlu uç noktalar)
- İçinde "demo" geçen anahtarlar -> gerçek çağrı yapılmaz, sahte cevap üretilir

Her sağlayıcı iki işlem sunar:
    list_models(...)  -> anahtarı doğrular ve kullanılabilir modelleri döndürür
    chat(...)         -> sistem talimatı + kullanıcı metniyle tek bir cevap üretir
"""

from __future__ import annotations

import re
import time

import anthropic
import openai

CLAUDE = "Claude (Anthropic)"
OPENAI = "OpenAI"
GEMINI = "Gemini (Google)"
GROQ = "Groq"
CUSTOM = "Özel uç nokta"
DEMO = "Demo"

BASE_URLS = {
    OPENAI: None,  # SDK varsayılanı
    GROQ: "https://api.groq.com/openai/v1",
    GEMINI: "https://generativelanguage.googleapis.com/v1beta/openai/",
}

CLAUDE_DEFAULT_MODEL = "claude-opus-5-5"
# Sunucu tarafı ret yedeklemesini (fallbacks) ve effort ayarını destekleyen Claude modelleri
CLAUDE_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
CLAUDE_EFFORT_PREFIXES = ("claude-fable", "claude-mythos", "claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-opus-4-8", "claude-opus-4-7")

# Model listesinden varsayılan seçerken tercih sırası (liste sağlayıcıdan canlı gelir)
PREFERRED = {
    OPENAI: ["gpt-5", "gpt-4.1", "gpt-4o"],
    GEMINI: ["gemini-flash-latest", "gemini-3.5-flash", "flash", "gemini"],  # *-latest her zaman güncel modeli gösterir
    GROQ: ["llama-3.3-70b", "llama"],
}
# Sohbet için uygun olmayan modelleri listeden ayıkla
NON_CHAT = re.compile(r"embed|whisper|tts|dall-e|image|audio|moderation|transcribe|realtime|search|guard|aqa|imagen|veo", re.I)

CHAT_TIMEOUT = 45.0
# Gemini ücretsiz kotası model başına ayrıdır: biri dolarsa (429) sıradakiyle devam edilir
GEMINI_FAST_MODEL = "gemini-flash-lite-latest"  # hızlı mod: en kısa cevap süresi
GEMINI_CHAT_FALLBACKS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash-lite"]
VERIFY_TIMEOUT = 20.0


class ProviderError(Exception):
    """Kullanıcıya gösterilecek, anlaşılır Türkçe hata."""


# ---------------------------------------------------------------------------
# Kullanım ve maliyet sayacı (bu oturum için)
# ---------------------------------------------------------------------------
# 1M token başına (giriş, çıkış) dolar — bilinen Claude modelleri. Diğerleri için maliyet tahmini gösterilmez.
PRICES = {"claude-opus-5-5": (4, 20), "claude-opus-5": (5, 25), "claude-sonnet-5-5": (2, 10), "claude-sonnet-5": (2, 10),
          "claude-haiku-5-5": (0.1, 0.5), "claude-fable-5-2": (8, 40), "claude-opus-4-8": (5, 25)}


class Usage:
    def __init__(self):
        self.lock = __import__("threading").Lock()
        self.rows: dict[tuple, dict] = {}
        self.started = time.time()

    def add(self, provider: str, model: str, kind: str, tin: int = 0, tout: int = 0, error: bool = False):
        with self.lock:
            r = self.rows.setdefault((provider, model, kind), {"provider": provider, "model": model, "kind": kind,
                                                                "count": 0, "in": 0, "out": 0, "errors": 0})
            if error:
                r["errors"] += 1
            else:
                r["count"] += 1
                r["in"] += int(tin or 0)
                r["out"] += int(tout or 0)

    def snapshot(self) -> dict:
        with self.lock:
            rows = [dict(r) for r in self.rows.values()]
        cost, priced = 0.0, False
        for r in rows:
            p = PRICES.get(r["model"])
            if p:
                r["cost"] = (r["in"] * p[0] + r["out"] * p[1]) / 1e6
                cost += r["cost"]
                priced = True
        return {"rows": rows, "requests": sum(r["count"] for r in rows), "errors": sum(r["errors"] for r in rows),
                "tokens": sum(r["in"] + r["out"] for r in rows), "cost": round(cost, 4) if priced else None,
                "since": self.started}


usage = Usage()


def est_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def exhausted_list() -> list[dict]:
    now = time.time()
    return [{"model": m, "seconds": int(u - now)} for (k, m), u in _exhausted.items() if u > now]


# Kotası dolan modeller: (anahtar, model) -> bu zamana kadar deneme. Böylece her istekte önce dolu
# modele gidip hata almakla saniyeler kaybedilmez, doğrudan çalışan modele geçilir.
_exhausted: dict[tuple[str, str], float] = {}


def quota_ok(key: str, model: str) -> bool:
    return time.time() >= _exhausted.get((key, model), 0)


def mark_exhausted(key: str, model: str, text: str = ""):
    _exhausted[(key, model)] = time.time() + retry_after(text)


def retry_after(text: str) -> float:
    """Google'ın 429 mesajından ne kadar bekleneceğini çıkar (günlük kota bittiyse uzun)."""
    if re.search(r"per ?day|daily", text or "", re.I):
        return 3600
    wait = re.search(r"retry in ([\d.]+)s", text or "")
    return float(wait.group(1)) + 1 if wait else 60


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def detect_provider(key: str) -> str:
    key = (key or "").strip()
    if "demo" in key.lower():
        return DEMO
    if key.startswith("sk-ant-"):
        return CLAUDE
    if key.startswith("gsk_"):
        return GROQ
    if key.startswith("AIza"):
        return GEMINI
    if key.startswith("sk-"):
        return OPENAI
    if re.match(r"^https?://", key):
        return CUSTOM
    return OPENAI


def split_custom(key: str) -> tuple[str, str]:
    """Özel uç nokta biçimi: 'http://localhost:11434/v1' veya 'http://adres/v1|anahtar'."""
    url, _, secret = key.partition("|")
    return url.strip(), (secret.strip() or "yok")


def pick_default(provider: str, models: list[str]) -> str:
    if provider == CLAUDE:
        return CLAUDE_DEFAULT_MODEL if CLAUDE_DEFAULT_MODEL in models or not models else models[0]
    for pref in PREFERRED.get(provider, []):
        for m in models:
            if pref in m:
                return m
    return models[0] if models else ""


def _openai_client(provider: str, key: str, timeout: float) -> openai.OpenAI:
    if provider == CUSTOM:
        url, secret = split_custom(key)
        return openai.OpenAI(api_key=secret, base_url=url, timeout=timeout, max_retries=1)
    return openai.OpenAI(api_key=key, base_url=BASE_URLS.get(provider), timeout=timeout, max_retries=1)


def _friendly(exc: Exception) -> str:
    """SDK hatalarını kullanıcıya anlaşılır mesaja çevir (en özelden en genele)."""
    if isinstance(exc, (anthropic.AuthenticationError, openai.AuthenticationError)):
        return "Anahtar geçersiz veya yetkisiz (401)."
    if isinstance(exc, (anthropic.PermissionDeniedError, openai.PermissionDeniedError)):
        return "Bu anahtarın bu işlem için izni yok (403)."
    if isinstance(exc, (anthropic.NotFoundError, openai.NotFoundError)):
        return "Model veya uç nokta bulunamadı (404). Ayarlardan başka bir model seçin."
    if isinstance(exc, (anthropic.RateLimitError, openai.RateLimitError)):
        return "İstek sınırı veya kota aşıldı (429). Biraz bekleyip tekrar deneyin."
    if isinstance(exc, (anthropic.BadRequestError, openai.BadRequestError)):
        return f"İstek reddedildi (400): {getattr(exc, 'message', exc)}"
    if isinstance(exc, (anthropic.APITimeoutError, openai.APITimeoutError)):
        return "Sağlayıcı zamanında cevap vermedi."
    if isinstance(exc, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return "Sağlayıcıya bağlanılamadı. İnternet bağlantısını veya adresi kontrol edin."
    if isinstance(exc, (anthropic.APIStatusError, openai.APIStatusError)):
        return f"Sağlayıcı hatası ({exc.status_code}): {getattr(exc, 'message', exc)}"
    return f"Beklenmeyen hata: {exc}"


# ---------------------------------------------------------------------------
# Doğrulama: anahtarla model listesini çek
# ---------------------------------------------------------------------------
def list_models(provider: str, key: str) -> list[str]:
    try:
        if provider == CLAUDE:
            client = anthropic.Anthropic(api_key=key, timeout=VERIFY_TIMEOUT, max_retries=1)
            models = [m.id for m in client.models.list(limit=100)]
        else:
            client = _openai_client(provider, key, VERIFY_TIMEOUT)
            models = [m.id for m in client.models.list()]
            if provider == GEMINI:
                models = [m.removeprefix("models/") for m in models]
            models = sorted({m for m in models if not NON_CHAT.search(m)})
    except Exception as exc:  # noqa: BLE001 - _friendly sınıflandırıyor
        raise ProviderError(_friendly(exc)) from exc
    return models


# ---------------------------------------------------------------------------
# Sohbet
# ---------------------------------------------------------------------------
def chat(provider: str, key: str, model: str, system: str, prompt: str, images: list | None = None) -> str:
    """images: [(etiket, JPEG baytları)] — kamera/ekran görüntüleri. Model görüntü desteklemiyorsa
    istek görüntüsüz tekrarlanır."""
    try:
        try:
            return _chat_any(provider, key, model, system, prompt, images or [])
        except (anthropic.BadRequestError, openai.BadRequestError, openai.UnprocessableEntityError):
            if not images:
                raise
            print(f"{provider}/{model} görüntü kabul etmedi; görüntüsüz tekrar deneniyor.")
            return _chat_any(provider, key, model, system + "\n(Not: bu model görüntüleri göremiyor.)", prompt, [])
    except ProviderError:
        usage.add(provider, model, "chat", error=True)
        raise
    except Exception as exc:  # noqa: BLE001
        usage.add(provider, model, "chat", error=True)
        raise _wrap(exc) from exc


def _wrap(exc: Exception) -> ProviderError:
    err = ProviderError(_friendly(exc))
    err.not_found = isinstance(exc, (anthropic.NotFoundError, openai.NotFoundError))  # model kaldırılmış olabilir
    err.rate_limited = isinstance(exc, (anthropic.RateLimitError, openai.RateLimitError))
    return err


# ---------------------------------------------------------------------------
# Akışlı sohbet: cevap kelime kelime gelir, ilk cümle hazır olur olmaz seslendirilebilir
# ---------------------------------------------------------------------------
def chat_stream(provider: str, key: str, model: str, system: str, prompt: str, images: list | None = None):
    """Cevabı parça parça üretir (generator). Claude için tek parça (sunucu tarafı yedek model desteğiyle)."""
    images = images or []
    started = False
    try:
        if provider == CLAUDE:
            yield chat(provider, key, model, system, prompt, images)
            return
        try:
            for piece in _stream_any(provider, key, model, system, prompt, images):
                started = True
                yield piece
        except (openai.BadRequestError, openai.UnprocessableEntityError):
            if started or not images:
                raise
            print(f"{provider}/{model} görüntü kabul etmedi; görüntüsüz tekrar deneniyor.")
            yield from _stream_any(provider, key, model, system + "\n(Not: bu model görüntüleri göremiyor.)", prompt, [])
    except ProviderError:
        raise
    except Exception as exc:  # noqa: BLE001
        usage.add(provider, model, "chat", error=True)
        raise _wrap(exc) from exc


def _stream_any(provider, key, model, system, prompt, images):
    if provider == GEMINI:
        return _stream_gemini(key, model, system, prompt, images)
    return _stream_openai(provider, key, model, system, prompt, images)


def _stream_openai(provider, key, model, system, prompt, images, retries: int = 1, **extra):
    if not model:
        raise ProviderError("Bu üye için model seçilmemiş. Ekip Ayarları'ndan bir model seçin.")
    client = _openai_client(provider, key, CHAT_TIMEOUT).with_options(max_retries=retries)
    stream = client.chat.completions.create(model=model, messages=_oa_messages(system, prompt, images), stream=True, **extra)
    out = []
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices and chunk.choices[0].delta else None
        if delta:
            out.append(delta)
            yield delta
    text = "".join(out)
    usage.add(provider, model, "chat", est_tokens(system + prompt) + 300 * len(images), est_tokens(text))
    if not text.strip():
        raise ProviderError("Model boş cevap döndürdü.")


def _stream_gemini(key, model, system, prompt, images):
    """Gemini akışı: kotası dolan / yoğun modeli ilk parça gelmeden fark edip sıradakine geçer."""
    models = list(dict.fromkeys([model, *GEMINI_CHAT_FALLBACKS] if model else GEMINI_CHAT_FALLBACKS))
    usable = [m for m in models if quota_ok(key, m)]
    if not usable:
        raise ProviderError("Google Gemini ücretsiz kotası tüm sohbet modellerinde doldu. "
                            "Biraz bekleyin (günlük kota ise yarın yenilenir) veya başka bir API anahtarı ekleyin.")
    last = None
    for m in usable:
        extra = {} if m in _no_reasoning_param or "lite" in m else {"reasoning_effort": "low"}
        for opts in ([extra, {}] if extra else [{}]):
            gen = _stream_openai(GEMINI, key, m, system, prompt, images, retries=0, **opts)
            try:
                first = next(gen)  # istek burada gider; hata varsa ilk parçadan önce yakalanır
            except openai.BadRequestError:
                if opts:
                    _no_reasoning_param.add(m)
                    continue
                raise
            except openai.RateLimitError as exc:
                mark_exhausted(key, m, str(exc)); usage.add(GEMINI, m, "chat", error=True); last = exc
                break
            except openai.InternalServerError as exc:
                last = exc
                break
            except openai.NotFoundError as exc:
                if m == model:
                    raise
                last = exc
                break
            yield first
            yield from gen
            return
    raise last or ProviderError("Gemini cevap veremedi.")


def _oa_messages(system: str, prompt: str, images: list | None):
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt if not images else [
        part for label, data in images for part in (
            {"type": "text", "text": f"[{label}]"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(data)}},
        )] + [{"type": "text", "text": prompt}]}]


_no_reasoning_param: set[str] = set()  # reasoning_effort'u kabul etmeyen modeller


def _chat_any(provider, key, model, system, prompt, images):
    if provider == CLAUDE:
        return _chat_claude(key, model or CLAUDE_DEFAULT_MODEL, system, prompt, images)
    if provider == GEMINI:
        return _chat_gemini(key, model, system, prompt, images)
    return _chat_openai_compatible(provider, key, model, system, prompt, images=images)


def _b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode()


def _chat_gemini(key: str, model: str, system: str, prompt: str, images: list | None = None) -> str:
    """Gemini: kotası dolan modeli atlar, kısa toplantı cevabı için uzun 'düşünmeyi' kapatır."""
    models = list(dict.fromkeys([model, *GEMINI_CHAT_FALLBACKS] if model else GEMINI_CHAT_FALLBACKS))
    usable = [m for m in models if quota_ok(key, m)]
    if not usable:
        raise ProviderError("Google Gemini ücretsiz kotası tüm sohbet modellerinde doldu. "
                            "Biraz bekleyin (günlük kota ise yarın yenilenir) veya başka bir API anahtarı ekleyin.")
    last = None
    for m in usable:
        # Toplantıda 1-3 cümlelik cevap için uzun düşünme gereksiz; en düşük seviyede düşünsün
        extra = {} if m in _no_reasoning_param or "lite" in m else {"reasoning_effort": "low"}
        try:
            return _chat_openai_compatible(GEMINI, key, m, system, prompt, retries=0, images=images, **extra)
        except openai.BadRequestError as exc:
            if not extra:
                raise
            _no_reasoning_param.add(m)  # bu model ayarı desteklemiyor: ayarsız tekrar dene
            try:
                return _chat_openai_compatible(GEMINI, key, m, system, prompt, retries=0, images=images)
            except openai.RateLimitError as exc2:
                mark_exhausted(key, m, str(exc2)); last = exc2
        except openai.RateLimitError as exc:
            mark_exhausted(key, m, str(exc)); usage.add(GEMINI, m, "chat", error=True)
            last = exc  # kota dolu: sıradaki model
        except openai.InternalServerError as exc:
            last = exc  # model yoğun: sıradaki model
        except openai.NotFoundError as exc:
            if m == model:
                raise
            last = exc
    raise last


def _chat_claude(key: str, model: str, system: str, prompt: str, images: list | None = None) -> str:
    client = anthropic.Anthropic(api_key=key, timeout=CHAT_TIMEOUT, max_retries=2)
    params = dict(
        model=model,
        max_tokens=2000,  # toplantı cevapları kısa tutuluyor (talimatla 1-3 cümle)
        system=system,
        messages=[{"role": "user", "content": prompt if not images else [
            block for label, data in images for block in (
                {"type": "text", "text": f"[{label}]"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(data)}},
            )] + [{"type": "text", "text": prompt}]}],
    )
    if model.startswith(CLAUDE_EFFORT_PREFIXES):
        params["output_config"] = {"effort": "low"}  # sohbet için hızlı ve yeterli

    if model in CLAUDE_FALLBACK_MODELS:
        # Güvenlik sınıflandırıcısı reddederse sunucu aynı isteği uygun modelle yeniden çalıştırır
        response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
    else:
        response = client.messages.create(**params)

    u = getattr(response, "usage", None)
    usage.add(CLAUDE, model, "chat", getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))
    if response.stop_reason == "refusal":
        raise ProviderError("Model bu isteğe cevap vermeyi reddetti.")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise ProviderError("Model boş cevap döndürdü.")
    return text


# ---------------------------------------------------------------------------
# Seslendirme (OpenAI TTS)
# ---------------------------------------------------------------------------
OPENAI_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar"]
TTS_MODELS = ["gpt-4o-mini-tts", "tts-1"]  # ilki talimat (ton) destekler; yoksa tts-1'e düşülür


def tts_openai(key: str, voice: str, text: str, instructions: str = "", speed: float = 1.0) -> bytes:
    """Metni OpenAI ile sese çevirir, MP3 baytlarını döndürür."""
    client = openai.OpenAI(api_key=key, timeout=60.0, max_retries=1)
    speed = min(max(float(speed or 1.0), 0.5), 2.0)
    last_exc = None
    for model in TTS_MODELS:
        params = dict(model=model, voice=voice or "alloy", input=text, response_format="mp3", speed=speed)
        if instructions and model != "tts-1":
            params["instructions"] = instructions
        try:
            audio = client.audio.speech.create(**params).read()
            usage.add(OPENAI, model, "tts", est_tokens(text), 0)
            return audio
        except (openai.NotFoundError, openai.BadRequestError, openai.PermissionDeniedError) as exc:
            last_exc = exc  # bu model/ses yoksa sıradakini dene
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(_friendly(exc)) from exc
    raise ProviderError(_friendly(last_exc))


# ---------------------------------------------------------------------------
# Seslendirme (Gemini TTS) — 30 hazır ses, Türkçe destekli
# ---------------------------------------------------------------------------
GEMINI_VOICES = {  # ses adı -> açıklama
    "Kore": "kadın, kararlı", "Aoede": "kadın, ferah", "Leda": "kadın, genç", "Zephyr": "kadın, parlak",
    "Callirrhoe": "kadın, rahat", "Autonoe": "kadın, net", "Despina": "kadın, akıcı", "Erinome": "kadın, berrak",
    "Laomedeia": "kadın, neşeli", "Achernar": "kadın, yumuşak", "Gacrux": "kadın, olgun", "Pulcherrima": "kadın, ileri",
    "Vindemiatrix": "kadın, nazik", "Sulafat": "kadın, sıcak",
    "Puck": "erkek, neşeli", "Charon": "erkek, bilgilendirici", "Fenrir": "erkek, heyecanlı", "Orus": "erkek, kararlı",
    "Enceladus": "erkek, nefesli", "Iapetus": "erkek, net", "Umbriel": "erkek, rahat", "Algieba": "erkek, akıcı",
    "Algenib": "erkek, boğuk", "Rasalgethi": "erkek, bilgilendirici", "Alnilam": "erkek, sağlam", "Schedar": "erkek, dengeli",
    "Achird": "erkek, samimi", "Zubenelgenubi": "erkek, gündelik", "Sadachbia": "erkek, canlı", "Sadaltager": "erkek, bilgili",
}
GEMINI_TTS_FALLBACK_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts", "gemini-2.5-flash-preview-tts"]
_gemini_tts_cache: dict[str, list[str]] = {}


def _gemini_request(key: str, path: str, body: dict | None = None, timeout: float = 60) -> dict:
    import json as _json
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/{path}",
        data=_json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = _json.loads(exc.read().decode()).get("error", {}).get("message", "")
        except Exception:  # noqa: BLE001
            pass
        messages = {400: "İstek reddedildi (400)", 401: "Anahtar geçersiz (401)", 403: "Anahtarın izni yok (403)",
                    404: "Model bulunamadı (404)", 429: "İstek sınırı veya kota aşıldı (429)"}
        err = ProviderError(f"{messages.get(exc.code, f'Gemini hatası ({exc.code})')}: {detail}".rstrip(": "))
        err.not_found = exc.code == 404
        err.retry_other = exc.code in (404, 429, 500, 503)
        err.rate_limited = exc.code == 429
        if exc.code == 429:
            err.retry_after = retry_after(detail)
            err.detail = detail
            err.args = ("Google Gemini ücretsiz kota sınırı doldu (429). " + (
                "Günlük kota bitti; yarın yenilenir." if err.retry_after >= 1800 else
                f"Yaklaşık {int(err.retry_after)} saniye sonra tekrar deneyin."),)
        raise err from exc
    except urllib.error.URLError as exc:
        raise ProviderError("Gemini'ye bağlanılamadı. İnternet bağlantısını kontrol edin.") from exc


def gemini_tts_models(key: str) -> list[str]:
    """Anahtarın erişebildiği Gemini ses modelleri, en yeni ve kararlı olan önce (önbellekli)."""
    if key in _gemini_tts_cache:
        return _gemini_tts_cache[key]
    try:
        data = _gemini_request(key, "models?pageSize=200", timeout=20)
        names = [m["name"].removeprefix("models/") for m in data.get("models", [])
                 if "-tts" in m["name"] and "generateContent" in m.get("supportedGenerationMethods", [])]
    except ProviderError:
        names = []

    def rank(name: str):
        ver = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        return (-float(ver.group(1)) if ver else 0, "preview" in name, "lite" in name, "pro" in name)

    models = sorted(names, key=rank) or GEMINI_TTS_FALLBACK_MODELS
    _gemini_tts_cache[key] = models
    return models


def tts_gemini(key: str, voice: str, text: str) -> bytes:
    """Metni Gemini ile sese çevirir, WAV baytlarını döndürür."""
    import base64
    import struct

    body = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice if voice in GEMINI_VOICES else "Kore"}}},
        },
    }
    models = [m for m in gemini_tts_models(key)[:4] if quota_ok(key, m)]
    if not models:
        err = ProviderError("Google Gemini ses kotası doldu; bir süre sistem sesi kullanılıyor.")
        err.rate_limited = True
        raise err
    for i, model in enumerate(models):
        try:
            data = _gemini_request(key, f"models/{model}:generateContent", body, timeout=30)
            usage.add(GEMINI, model, "tts", est_tokens(text), 0)
            break
        except ProviderError as exc:
            if getattr(exc, "rate_limited", False):
                mark_exhausted(key, model, getattr(exc, "detail", "")); usage.add(GEMINI, model, "tts", error=True)
            if not getattr(exc, "retry_other", False) or i == len(models) - 1:
                raise
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    inline = next((p.get("inlineData") or p.get("inline_data") for p in parts if p.get("inlineData") or p.get("inline_data")), None)
    if not inline:
        raise ProviderError("Gemini ses döndürmedi.")
    audio = base64.b64decode(inline["data"])
    if audio[:4] == b"RIFF":
        return audio
    # Ham PCM (audio/L16;rate=24000) geldiyse WAV başlığı ekle
    rate = int((re.search(r"rate=(\d+)", inline.get("mimeType", "")) or [0, 24000])[1])
    header = b"RIFF" + struct.pack("<I", 36 + len(audio)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(audio))
    return header + audio


# ---------------------------------------------------------------------------
# Ses tanıma (konuşmayı yazıya dökme)
# ---------------------------------------------------------------------------
STT_ORDER = [OPENAI, GROQ, GEMINI]  # ekipte varsa bu sırayla tercih edilir
STT_MODELS = {
    OPENAI: ["gpt-4o-mini-transcribe", "whisper-1"],
    GROQ: ["whisper-large-v3-turbo", "whisper-large-v3"],
}
GEMINI_STT_FALLBACKS = ["gemini-flash-lite-latest", "gemini-2.5-flash-lite", "gemini-flash-latest"]


def transcribe(provider: str, key: str, wav: bytes, model_hint: str = "", names: list[str] | None = None) -> str:
    """WAV ses kaydını Türkçe metne çevirir."""
    hint = ("Konuşmada geçebilecek isimler: " + ", ".join(names) + ".") if names else ""
    if provider == GEMINI:
        # Seçili model kaldırıldıysa (404) veya geçici olarak yoğunsa (503) sıradaki modeli dene
        models = [m for m in dict.fromkeys(m for m in (*GEMINI_STT_FALLBACKS, model_hint) if m and m.startswith("gemini"))
                  if quota_ok(key, m)]
        if not models:
            raise ProviderError("Google Gemini ses tanıma kotası doldu. Biraz bekleyin veya yazarak devam edin.")
        for i, model in enumerate(models):
            try:
                text = _transcribe_gemini(key, wav, model, hint)
                usage.add(GEMINI, model, "stt", len(wav) // 32000 * 32, est_tokens(text))
                return text
            except ProviderError as exc:
                if getattr(exc, "rate_limited", False):
                    mark_exhausted(key, model, getattr(exc, "detail", "")); usage.add(GEMINI, model, "stt", error=True)
                if not getattr(exc, "retry_other", False) or i == len(models) - 1:
                    raise
    if provider not in STT_MODELS:
        raise ProviderError(f"{provider} ses tanıma desteklemiyor.")
    client = _openai_client(provider, key, 60.0)
    last_exc = None
    for model in STT_MODELS[provider]:
        try:
            result = client.audio.transcriptions.create(
                model=model, file=("konusma.wav", wav, "audio/wav"), language="tr", prompt=hint or None,
            )
            usage.add(provider, model, "stt", 0, est_tokens(result.text or ""))
            return (result.text or "").strip()
        except (openai.NotFoundError, openai.BadRequestError, openai.PermissionDeniedError) as exc:
            last_exc = exc  # bu model yoksa sıradakini dene
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(_friendly(exc)) from exc
    raise ProviderError(_friendly(last_exc))


def _transcribe_gemini(key: str, wav: bytes, model: str, hint: str) -> str:
    """Gemini'nin yerel generateContent uç noktasıyla yazıya dökme (ses girdisi destekli)."""
    import base64

    body = {
        "contents": [{"parts": [
            {"text": "Bu ses kaydındaki konuşmayı Türkçe olarak, söylendiği gibi yazıya dök. "
                     "Sadece söylenen metni yaz, açıklama ekleme. Anlaşılır konuşma yoksa hiçbir şey yazma. " + hint},
            {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(wav).decode()}},
        ]}],
        "generationConfig": {"temperature": 0},
    }
    data = _gemini_request(key, f"models/{model}:generateContent", body, timeout=30)
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


def _chat_openai_compatible(provider: str, key: str, model: str, system: str, prompt: str, retries: int = 1,
                            images: list | None = None, **extra) -> str:
    if not model:
        raise ProviderError("Bu üye için model seçilmemiş. Ekip Ayarları'ndan bir model seçin.")
    client = _openai_client(provider, key, CHAT_TIMEOUT).with_options(max_retries=retries)
    response = client.chat.completions.create(model=model, messages=_oa_messages(system, prompt, images), **extra)
    u = getattr(response, "usage", None)
    usage.add(provider, model, "chat", getattr(u, "prompt_tokens", 0) or est_tokens(system + prompt),
              getattr(u, "completion_tokens", 0))
    text = (response.choices[0].message.content or "").strip() if response.choices else ""
    if not text:
        raise ProviderError("Model boş cevap döndürdü.")
    return text
