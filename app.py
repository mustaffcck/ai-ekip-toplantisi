"""
AI Ekip Toplantısı — Python sunucusu

Kurulum (bir kez):
    pip install -r requirements.txt

Çalıştırma (veya baslat.bat'a çift tıklayın):
    python app.py                 -> kendi masaüstü penceresinde açılır
    python app.py --browser       -> tarayıcıda açar
    python app.py --server-only --port 8765   -> sadece sunucu

Gerçek API'ler: Claude (anthropic SDK), OpenAI / Gemini / Groq / özel uç nokta (openai SDK).
İçinde "demo" geçen anahtarlar gerçek çağrı yapmaz, sahte cevap üretir.
"""

import argparse
import json
import random
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import extras
import providers

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_FILE = BASE_DIR / "data" / "config.json"
TTS_CACHE_DIR = BASE_DIR / "data" / "ses-onbellek"   # üretilen sesler: aynı cümle tekrar üretilmez
TTS_CACHE_MAX = 300
MEETINGS_DIR = BASE_DIR / "data" / "toplantilar"     # kayıtlı toplantılar (sonra devam edilebilir)
AVATAR_DIR = BASE_DIR / "avatarlar"                  # asistan resimleri (ayarlardan seçilir)
MEMORY_FILE = BASE_DIR / "data" / "hafiza.json"      # toplantılar arası kalıcı hafıza
VISUAL_MAX_AGE = 120  # sn: kamera karesi bundan eskiyse cevaba eklenmez
MAX_AI = 4

ROLES = {
    "uzman": "Teknik Uzman",
    "elestirmen": "Eleştirmen",
    "yaratici": "Yaratıcı",
    "moderator": "Moderatör",
    "analist": "Analist",
    "ozel": "Özel",
}
TONES = {"resmi": "Resmi", "samimi": "Samimi", "esprili": "Esprili", "kisa": "Kısa ve net"}


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def tr_lower(s: str) -> str:
    """Türkçe'ye uygun küçük harf: I -> ı, İ -> i."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def lower_first(s: str) -> str:
    return tr_lower(s[:1]) + s[1:] if s else s


def has_word(message: str, word: str) -> bool:
    word = (word or "").strip()
    if not word:
        return False
    return re.search(r"(^|[^\w])" + re.escape(tr_lower(word)), tr_lower(message)) is not None


# ---------------------------------------------------------------------------
# Ayar deposu (data/config.json)
# ---------------------------------------------------------------------------
class ConfigStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def load(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def save(self, data):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Doğrulama
# ---------------------------------------------------------------------------
def verify_key(key: str, provider: str) -> dict:
    key = (key or "").strip()
    if not key:
        return {"ok": False, "msg": "✗ Anahtar boş."}
    name = providers.detect_provider(key) if provider in ("", "auto", None) else provider

    if name == providers.DEMO:
        time.sleep(random.uniform(0.4, 0.9))  # ağ gecikmesi taklidi
        if len(key) < 10:
            return {"ok": False, "msg": "✗ Demo anahtarı en az 10 karakter olmalı"}
        return {"ok": True, "provider": name, "models": ["demo"], "model": "demo",
                "msg": "✓ Demo modu — gerçek API çağrısı yapılmayacak"}

    try:
        models = providers.list_models(name, key)
    except providers.ProviderError as exc:
        return {"ok": False, "msg": f"✗ {name}: {exc}"}
    model = providers.pick_default(name, models)
    return {"ok": True, "provider": name, "models": models, "model": model,
            "msg": f"✓ Doğrulandı — {name} · {len(models)} model bulundu"}


# ---------------------------------------------------------------------------
# Sahte yapay zeka motoru
# ---------------------------------------------------------------------------
STOP_WORDS = set(
    "bir bu şu ve ile için ne nasıl mi mı mu mü da de ki ama çok daha en gibi sen siz ben biz o ona "
    "bunu şunu var yok olsun olur neden niye hangi peki evet hayır hakkında düşünüyorsun "
    "düşünüyorsunuz olmalı fikrin fikriniz sence".split()
)

BANK = {
    "uzman": [
        'Teknik açıdan "{t}" için önce mimariyi netleştirmemiz lazım. Küçük bir prototiple başlayıp ölçeklemeyi sonra düşünelim.',
        '"{t}" konusunda üç adım öneriyorum: gereksinimleri yaz, basit bir sürüm çıkar, sonra performansı ölç.',
        'Bence "{t}" uygulanabilir. Asıl risk entegrasyon tarafında; onu erkenden test etmeliyiz.',
    ],
    "elestirmen": [
        'Bir dakika — "{t}" kulağa hoş geliyor ama gerçekten kullanıcının sorununu çözüyor mu? Kanıt göremedim.',
        '"{t}" için en zayıf nokta bence zamanlama. Daha önce kim denedi ve neden başaramadı?',
        'Eleştirel bakarsam: "{t}" fikrinde maliyet ve bakım yükü hafife alınıyor.',
    ],
    "yaratici": [
        'Peki ya "{t}" işini tamamen tersten düşünsek? Kullanıcı bizi değil, biz kullanıcıyı bulsak!',
        'Aklıma bir şey geldi: "{t}" için oyunlaştırma ekleyelim, insanlar rozet toplamayı seviyor.',
        '"{t}"… Bunu bir hikâyeye çevirelim; ürün değil, bir deneyim satalım.',
    ],
    "analist": [
        'Verilere bakarsak "{t}" için önce küçük bir A/B testi yapmalıyız. Tahmini etki %5–10 arası olabilir.',
        '"{t}" için ölçmemiz gereken üç metrik: kullanım sıklığı, elde tutma ve edinme maliyeti.',
        'Rakamsal olarak "{t}" mantıklı görünüyor, ama önce pazar büyüklüğünü netleştirelim.',
    ],
    "moderator": [
        'Toparlayalım: "{t}" üzerinde konuşuyoruz. Herkesten tek cümlelik bir görüş alalım mı?',
        'Güzel noktalar. "{t}" için bir karar verip sonraki adıma geçmeyi öneriyorum.',
        'Zamanı iyi kullanalım; "{t}" konusunu 5 dakikada kapatıp aksiyon maddelerini yazalım.',
    ],
    "ozel": [
        '"{t}" hakkında kendi bakış açımla şunu söyleyebilirim: daha fazla detay duymak isterim.',
        '"{t}" ilginç. Bana verilen talimatlara göre bunu dikkatle değerlendiriyorum.',
    ],
}


class AIEngine:
    def __init__(self):
        self.rr = 0  # "sırayla" modu için sayaç
        self.lock = threading.Lock()

    # --- konu çıkarımı ---
    def topic_of(self, message: str, team: list, default_topic: str) -> str:
        names = {tr_lower(a["name"]) for a in team}
        words = re.sub(r"[^\w\s]", " ", tr_lower(message)).split()
        words = [w for w in words if len(w) > 3 and w not in STOP_WORDS and w not in names]
        return " ".join(words[:3]) or default_topic or "bu konu"

    # --- ton uygulama ---
    @staticmethod
    def apply_tone(text: str, ai: dict) -> str:
        tone = ai.get("tone", "samimi")
        if tone == "resmi":
            return "Değerli ekip, " + lower_first(text).replace("!", ".")
        if tone == "esprili":
            return text + " " + random.choice(
                ["😄", "(Kahvemi bitirmeden bunu söylemek zorundaydım.)", "Bunu bir yere not edin, ileride ünlü olacak. 😎"]
            )
        if tone == "kisa":
            return re.split(r"(?<=[.!?])\s", text)[0]
        if re.match(r"^(bence|peki|bir dakika)", text, re.I):
            return text
        prefix = random.choice(["Bence ", "Şöyle düşünüyorum: ", ""])
        return prefix + lower_first(text) if prefix else text

    # --- cevap üretimi (gerçek API'ye geçerken burayı değiştir) ---
    def generate(self, ai: dict, message: str, prev: dict | None, team: list, topic: str) -> str:
        t = self.topic_of(message, team, topic)
        text = random.choice(BANK.get(ai.get("role"), BANK["ozel"])).format(t=t)
        if prev and random.random() < 0.6:
            text = random.choice(
                [f"{prev['name']}'e katılıyorum, ama ekleyeyim: ", f"{prev['name']}'den farklı düşünüyorum. ", f"{prev['name']} güzel söyledi. "]
            ) + lower_first(text)
        text = self.apply_tone(text, ai)
        behavior = (ai.get("behavior") or "").strip()
        if behavior and random.random() < 0.5:
            text += f" (Talimatım gereği: {behavior[:80]})"
        return text

    def greet(self, ai: dict) -> str:
        role = ROLES.get(ai.get("role"), "Üye")
        g = {
            "resmi": f"Merhaba, ben {ai['name']}. {role} olarak katılıyorum.",
            "samimi": f"Selam! Ben {ai['name']}, bugün {tr_lower(role)} benim 🙂",
            "esprili": f"{ai['name']} burada! Kahvem hazır, {tr_lower(role)} modundayım. ☕",
            "kisa": f"{ai['name']}, hazırım.",
        }
        return g.get(ai.get("tone"), g["samimi"])

    # --- kim cevap verecek? ---
    def choose_responders(self, message: str, team: list, reply_mode: str) -> list:
        silenced, called, first = set(), [], []
        for ai in team:
            if has_word(message, ai["name"]):
                called.append(ai)
            for rule in ai.get("rules", []):
                if not has_word(message, rule.get("word")):
                    continue
                action = rule.get("action", "respond")
                if action == "silent":
                    silenced.add(ai["id"])
                elif action == "first":
                    first.append(ai)
                else:
                    called.append(ai)

        seen, result = set(), []
        for ai in first + called:
            if ai["id"] not in seen and ai["id"] not in silenced:
                seen.add(ai["id"])
                result.append(ai)
        if result:
            return result

        candidates = [a for a in team if not a.get("onlyWhenCalled") and a["id"] not in silenced]
        if not candidates:
            return []
        if reply_mode == "all":
            return candidates
        if reply_mode == "random":
            return [random.choice(candidates)]
        with self.lock:
            pick = candidates[self.rr % len(candidates)]
            self.rr += 1
        return [pick]


# ---------------------------------------------------------------------------
# Toplantı durumu ve gerçek yapay zeka çağrıları
# ---------------------------------------------------------------------------
HISTORY_LINES = 30  # modele gönderilen son toplantı satırı sayısı


def system_prompt(ai: dict, team: list, topic: str, fast: bool = False, image_labels: list[str] | None = None,
                  extra: list[str] | None = None) -> str:
    others = ", ".join(f"{a['name']} ({ROLES.get(a.get('role'), 'Üye')})" for a in team if a["id"] != ai["id"])
    lines = [
        f"Senin adın {ai['name']}. Bir yapay zeka ekibinin üyesisin ve kullanıcıyla görüntülü bir toplantıdasın.",
        f"Ekipteki diğer üyeler: {others or 'yok'}.",
        f"Rolün: {ROLES.get(ai.get('role'), 'Üye')}. Konuşma tonun: {TONES.get(ai.get('tone'), 'Samimi')}.",
    ]
    if topic:
        lines.append(f"Toplantının konusu: {topic}.")
    if (ai.get("behavior") or "").strip():
        lines.append(f"Kullanıcının sana özel talimatı: {ai['behavior'].strip()}")
    lines += [
        "Toplantıda sesli konuşuyormuş gibi cevap ver: Türkçe, " + ("1-2 kısa cümle" if fast else "1-3 cümle") + ", konuşma dilinde.",
        "Markdown, madde işareti veya başlık kullanma; cevabın başına kendi adını yazma.",
        "Diğer üyelerin söylediklerine gerektiğinde adlarıyla atıf yapabilirsin; onların yerine konuşma.",
    ]
    mod = moderator_of(team)
    if mod and mod["id"] == ai["id"]:
        lines.append("Sen bu toplantının MODERATÖRÜSÜN: tartışmayı yönet, konu dışına çıkılırsa nazikçe toparla, ara ara "
                     "kısa özet yap, gerektiğinde bir sonraki sözü adıyla birine ver ('Ayşe, sen ne düşünüyorsun?'). "
                     "Karar gerekiyorsa oylama başlat ('Oylayalım: … Evet mi hayır mı?') ve sonucu açıkla.")
    elif mod:
        lines.append(f"Toplantının moderatörü {mod['name']}; onun yönlendirmelerine uy, oylama başlatırsa net oy ver.")
    lines += [x for x in (extra or []) if x]
    if image_labels:
        lines.append(
            "Mesajla birlikte şu canlı görüntüler ekte: " + ", ".join(image_labels) + ". "
            "Bunlar toplantıda kullanıcının kamerası ve ekranı; sen onları görüyorsun. Kullanıcı sorarsa ya da konuyla "
            "ilgiliyse gördüğünü kısaca yorumla (ekrandaki yazı, kod, tasarım, hata vb.). Görmediğin şeyi uydurma.")
    return "\n".join(lines)


class Meeting:
    """Süren toplantı: konuşma dökümü (genel + özel mesajlar), paylaşılan belgeler, kamera karesi ve
    ekran paylaşımı durumu. Döküm her mesajda diske kaydedilir."""

    def __init__(self):
        self.lock = threading.Lock()
        # (konuşan, metin, ai_id, özel_kime): ai_id None ise kullanıcı; özel_kime doluysa sadece o üye görür
        self.transcript: list[tuple[str, str, str | None, str | None]] = []
        self.documents: list[dict] = []
        self.last_user_message = ""
        self.id = ""
        self.title = ""
        self.created = 0.0
        self.camera: tuple[bytes, float] | None = None  # (JPEG, zaman)
        self.screen_on = False

    def reset(self, title: str = ""):
        with self.lock:
            self.transcript.clear()
            self.documents = []
            self.last_user_message = ""
            self.id = time.strftime("%Y%m%d-%H%M%S") + f"-{random.randint(0, 0xFFFF):04x}"
            self.title = title
            self.created = time.time()
            self.camera = None
            self.screen_on = False

    def add(self, speaker: str, text: str, ai_id: str | None = None, to: str | None = None):
        with self.lock:
            self.transcript.append((speaker, text, ai_id, to))
            if ai_id is None and not to and not self.title:
                self.title = text[:60]  # ilk kullanıcı mesajı başlık olur
        self.save()

    def public(self) -> list[tuple]:
        with self.lock:
            return [e for e in self.transcript if not e[3]]

    # --- kayıt ---
    def save(self):
        """Toplantıyı diske yaz. Kullanıcı en az bir şey söylemediyse (sadece selamlaşma) kaydetme."""
        import base64
        with self.lock:
            if not self.id or not (any(e[2] is None for e in self.transcript) or self.documents):
                return
            data = {"id": self.id, "title": self.title or "Toplantı", "created": self.created, "updated": time.time(),
                    "transcript": [{"speaker": s, "text": t, "aiId": a, "to": to} for s, t, a, to in self.transcript],
                    "documents": [{k: (base64.b64encode(v).decode() if k == "image" else v) for k, v in d.items()}
                                  for d in self.documents]}
        try:
            MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = MEETINGS_DIR / f"{data['id']}.json.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(MEETINGS_DIR / f"{data['id']}.json")
        except OSError as exc:
            print(f"Toplantı kaydedilemedi: {exc}")

    def load(self, meeting_id: str) -> bool:
        import base64
        path = meeting_file(meeting_id)
        if not path or not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        with self.lock:
            self.id, self.title = data["id"], data.get("title", "")
            self.created = data.get("created", time.time())
            self.transcript = [(e["speaker"], e["text"], e.get("aiId"), e.get("to")) for e in data.get("transcript", [])]
            self.documents = [{k: (base64.b64decode(v) if k == "image" else v) for k, v in d.items()}
                              for d in data.get("documents", [])]
            self.last_user_message = next((e[1] for e in reversed(self.transcript) if e[2] is None and not e[3]), "")
            self.camera = None
            self.screen_on = False
        return True

    # --- belgeler ---
    def add_document(self, doc: dict):
        with self.lock:
            self.documents = [d for d in self.documents if d["name"] != doc["name"]] + [doc]
        self.save()

    def remove_document(self, name: str):
        with self.lock:
            self.documents = [d for d in self.documents if d["name"] != name]
        self.save()

    def doc_list(self) -> list[dict]:
        with self.lock:
            return [{"name": d["name"], "kind": d["kind"], "info": d.get("info", "")} for d in self.documents]

    # --- görüntü ---
    def visuals(self) -> list[tuple[str, bytes]]:
        """Cevaba eklenecek görüntüler: güncel kamera karesi, (paylaşılıyorsa) o anki ekran ve paylaşılan resimler."""
        images = []
        with self.lock:
            cam, screen_on = self.camera, self.screen_on
            pics = [d for d in self.documents if d["kind"] == "image"][-3:]
        if cam and time.time() - cam[1] < VISUAL_MAX_AGE:
            images.append(("Kullanıcının kamera görüntüsü", cam[0]))
        if screen_on:
            shot = capture_screen()
            if shot:
                images.append(("Kullanıcının paylaştığı ekran", shot))
        images += [(f"Paylaşılan resim: {d['name']}", d["image"]) for d in pics]
        return images

    def prompt_for(self, ai: dict, private: bool = False, mode: str = "") -> str:
        """Modelin göreceği döküm: genel mesajlar + sadece bu üyeye özel olanlar."""
        with self.lock:
            visible = [e for e in self.transcript if not e[3] or e[3] == ai["id"]][-HISTORY_LINES:]
        lines = []
        for s, t, a, to in visible:
            if to and a is None:
                s = f"{s} (SADECE SANA özel mesaj, diğerleri görmüyor)"
            elif to:
                s = f"{s} (kullanıcıya özel cevabın)"
            lines.append(f"{s}: {t}")
        last_public = next((e for e in reversed(visible) if not e[3]), None)
        if private:
            ask = (f"Kullanıcı sana, {ai['name']}, özel mesaj gönderdi; ekipteki diğerleri bunu görmüyor ve duymuyor. "
                   "Sadece ona, gizli bir yan sohbet gibi cevap ver.")
        elif mode == "wrap":
            ask = (f"Sen toplantının moderatörüsün, {ai['name']}. Tartışmayı kısa bir özetle bağla: ortaya çıkan ana "
                   "fikirleri ve varsa kararı söyle, sonra kullanıcıya bir sonraki adımı ya da görüşünü sor.")
        elif last_public and last_public[2] is not None:
            ask = (f"Şimdi söz sende, {ai['name']}. Ekip arkadaşlarının son söylediklerine doğrudan cevap ver: "
                   "katıl, itiraz et ya da yeni bir fikir ekleyerek tartışmayı bir adım ilerlet. "
                   "Gerekirse bir arkadaşına adıyla soru sor. Söylenenleri tekrar etme.")
        else:
            ask = f"Şimdi söz sende, {ai['name']}. Kullanıcının son söylediğine cevap ver."
        return "Toplantı dökümü (en eski en üstte):\n" + "\n".join(lines) + f"\n\n{ask} Sadece kendi söyleyeceğini yaz."

    def next_speaker(self, team: list) -> dict | None:
        """Yapay zekalar arası tartışmada sıradaki konuşmacı:
        1) son konuşan birine doğrudan seslendiyse ("Ayşe, sen ne dersin?") o kişi,
        2) moderatör varsa ve son 3 konuşmada söz almadıysa moderatör (tartışmayı toparlasın),
        3) yoksa en uzun süredir konuşmayan üye (böylece hep aynı iki kişi konuşmaz)."""
        transcript = self.public()
        if len(team) < 2 or not transcript or transcript[-1][2] is None:
            return None
        last_id, last_text = transcript[-1][2], transcript[-1][1]
        others = [a for a in team if a["id"] != last_id]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", last_text) if s.strip()]
        for a in others:
            for s in sentences:
                # Soru içinde adı geçiyor ya da cümle "Ayşe, ..." diye ona hitapla başlıyorsa söz ondadır
                # ("Ayşe'ye katılıyorum" gibi atıflar sayılmaz)
                if has_word(s, a["name"]) and (s.endswith("?") or tr_lower(s).startswith(tr_lower(a["name"]) + ",")):
                    return a
        mod = moderator_of(team)
        if mod and mod["id"] != last_id:
            recent_ai = []
            for e in reversed(transcript):
                if e[2] is None:
                    break
                recent_ai.append(e[2])
            if len(recent_ai) >= 3 and mod["id"] not in recent_ai[:3]:
                return mod
        candidates = [a for a in others if not a.get("onlyWhenCalled")]
        if not candidates:
            return None
        last_spoke = {a["id"]: -1 for a in candidates}
        for i, e in enumerate(transcript):
            if e[2] in last_spoke:
                last_spoke[e[2]] = i
        return min(candidates, key=lambda a: last_spoke[a["id"]])

    def hands(self, team: list) -> list[str]:
        """Söz isteyenler (el kaldıranlar): önerilen sıradaki konuşmacı önce, ardından adı geçen ya da
        bir süredir konuşmayan bir üye daha."""
        first = self.next_speaker(team)
        transcript = self.public()
        last_id = transcript[-1][2] if transcript else None
        ids = [first["id"]] if first else []
        rest = [a for a in team if a["id"] not in ids and a["id"] != last_id and not a.get("onlyWhenCalled")]
        random.shuffle(rest)
        ids += [a["id"] for a in rest[:1]]
        return ids

    def prev_ai_since_user(self, team: list) -> dict | None:
        for e in reversed(self.public()):
            if e[2] is None:
                return None
            return next((a for a in team if a["id"] == e[2]), None)
        return None


def moderator_of(team: list) -> dict | None:
    """Rolü 'Moderatör' olan ilk üye toplantının moderatörüdür."""
    return next((a for a in team if a.get("role") == "moderator"), None)

meeting = Meeting()


def meeting_file(meeting_id: str):
    if not re.fullmatch(r"[\w-]{1,64}", meeting_id or ""):
        return None  # dosya yolu oyunlarına karşı sadece güvenli kimlikler
    return MEETINGS_DIR / f"{meeting_id}.json"


def list_meetings() -> list[dict]:
    items = []
    for f in MEETINGS_DIR.glob("*.json") if MEETINGS_DIR.exists() else []:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            items.append({"id": d["id"], "title": d.get("title") or "Toplantı", "updated": d.get("updated", 0),
                          "count": len(d.get("transcript", []))})
        except (OSError, ValueError, KeyError):
            continue
    return sorted(items, key=lambda m: m["updated"], reverse=True)


_screen_lock = threading.Lock()
_screen_cache: tuple[bytes, float] | None = None


def capture_screen(max_width: int = 1280) -> bytes | None:
    """Ana ekranın görüntüsünü JPEG olarak al. Uygulamanın kendi penceresi sadece bu karenin alındığı
    ~0,1 saniye boyunca ekran görüntülerinden gizlenir (asistanlar arkadaki ekranı görsün); geri kalan
    her an pencere senin ekran görüntülerinde ve kayıtlarında normal görünür.
    Kısa süre içinde tekrar istenirse aynı kare kullanılır."""
    global _screen_cache
    with _screen_lock:
        if _screen_cache and time.time() - _screen_cache[1] < 1.0:
            return _screen_cache[0]
        try:
            import io
            from PIL import ImageGrab
            hidden = hide_window_from_capture(True)
            try:
                if hidden:
                    time.sleep(0.1)  # Windows'un pencereyi görüntüden çıkarması için bir-iki kare
                img = ImageGrab.grab()
            finally:
                if hidden:
                    hide_window_from_capture(False)
            if img.width > max_width:
                img = img.resize((max_width, round(img.height * max_width / img.width)))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=70)
            _screen_cache = (buf.getvalue(), time.time())
            return _screen_cache[0]
        except Exception as exc:  # noqa: BLE001
            print(f"Ekran görüntüsü alınamadı: {exc}")
            return None


def build_request(ai: dict, config: dict, private: bool = False, mode: str = "") -> tuple[dict, str]:
    """Bir üyenin cevabı için model isteğini hazırla: sistem talimatı (rol, moderatörlük, hafıza, belgeler),
    döküm ve görüntüler. Hızlı modda Gemini en hızlı modelle çalışır (ayarlardaki model değişmez)."""
    team = [a for a in config.get("apis", []) if a.get("status") == "ok"]
    images = meeting.visuals()
    provider = ai.get("providerName") or providers.detect_provider(ai.get("key", ""))
    fast = bool(config.get("fast"))
    with meeting.lock:
        docs = list(meeting.documents)
    system = system_prompt(ai, team, config.get("topic", ""), fast, [l for l, _ in images],
                           extra=[memory.prompt(), extras.docs_prompt(docs)])
    model = ai.get("model", "")
    if fast and provider == providers.GEMINI and "lite" not in model:
        model = providers.GEMINI_FAST_MODEL
    args = dict(provider=provider, key=ai.get("key", "").strip(), system=system,
                prompt=meeting.prompt_for(ai, private, mode), images=images)
    return args, model


def demo_reply(ai: dict, config: dict, private: bool = False, mode: str = "") -> str:
    team = [a for a in config.get("apis", []) if a.get("status") == "ok"]
    images = meeting.visuals()
    time.sleep(random.uniform(0.3, 0.7))
    if mode == "wrap":
        text = "Özetlersek: güzel fikirler çıktı, en güçlüsünü küçük bir deneme ile test edelim. Sen ne dersin, devam edelim mi?"
    else:
        text = engine.generate(ai, meeting.last_user_message, None if private else meeting.prev_ai_since_user(team),
                               team, config.get("topic", ""))
    if private:
        text = "Aramızda kalsın: " + text
    with meeting.lock:
        ndocs = len(meeting.documents)
    if images:  # demo gerçekten göremez; sadece görüntünün geldiğini belli eder
        seen = " ve ".join("ekranını" if "ekran" in l else "kameranı" if "kamera" in l else "resmi" for l, _ in images[:2])
        text = f"({seen} görüyorum) " + text
    elif ndocs:
        text = f"({ndocs} belgeyi okudum) " + text
    return text


def produce_reply(ai: dict, config: dict, private: bool = False, mode: str = "") -> tuple[str, str | None]:
    if ai.get("providerName") == providers.DEMO:
        return demo_reply(ai, config, private, mode), None
    args, model = build_request(ai, config, private, mode)
    try:
        return providers.chat(model=model, **args), None
    except providers.ProviderError as exc:
        # Seçili model sağlayıcıdan kaldırıldıysa güncel modele geç ve bunu kaydet
        alt = providers.pick_default(args["provider"], ai.get("models") or [])
        if not getattr(exc, "not_found", False) or not alt or alt == model:
            raise
        text = providers.chat(model=alt, **args)
        print(f"{ai['name']}: '{model}' modeli kullanılamıyor, '{alt}' modeline geçildi.")
        fresh = store.load() or config
        for a in fresh.get("apis", []):
            if a["id"] == ai["id"]:
                a["model"] = alt
        store.save(fresh)
        return text, alt


def learn_memory(config: dict) -> list[str]:
    """Toplantı dökümünden kalıcı bilgileri çıkar ve hafızaya ekle (ilk gerçek API'li üye ile)."""
    if not memory.load()["enabled"]:
        return []
    team = [a for a in config.get("apis", []) if a.get("status") == "ok"]
    member = next((a for a in team if a.get("providerName") not in (providers.DEMO, None)), None)
    with meeting.lock:
        lines = [f"{s}: {t}" for s, t, a, to in meeting.transcript[-60:]]
        has_user = any(a is None for _, _, a, _ in meeting.transcript)
    if not member or not has_user:
        return []
    provider = member["providerName"]
    model = providers.GEMINI_FAST_MODEL if provider == providers.GEMINI else member.get("model", "")
    current = "\n".join("- " + i["text"] for i in memory.load()["items"]) or "(boş)"
    text = providers.chat(provider, member.get("key", "").strip(), model, extras.LEARN_PROMPT,
                          f"Mevcut hafıza:\n{current}\n\nToplantı dökümü:\n" + "\n".join(lines))
    return memory.add(extras.parse_learned(text))


def safe_avatar(name: str):
    name = Path(name or "").name
    path = AVATAR_DIR / name
    if name and path.suffix.lower() in extras.IMAGE_EXT and path.is_file():
        return path
    return None


# ---------------------------------------------------------------------------
# HTTP sunucusu
# ---------------------------------------------------------------------------
store = ConfigStore(DATA_FILE)
engine = AIEngine()
memory = extras.Memory(MEMORY_FILE)


def default_config() -> dict:
    return {"apis": [], "replyMode": "one", "topic": "", "tts": True}


def openai_tts_key(config: dict, ai: dict | None = None) -> str | None:
    """Seslendirme için OpenAI anahtarı: önce üyenin kendisi, yoksa ekipteki ilk OpenAI üyesi."""
    team = [a for a in config.get("apis", []) if a.get("status") == "ok" and a.get("providerName") == providers.OPENAI]
    if ai and ai in team:
        return ai.get("key", "").strip()
    return team[0].get("key", "").strip() if team else None


def provider_key(config: dict, provider: str, ai: dict | None = None) -> str | None:
    """Belirli sağlayıcının anahtarı: önce üyenin kendisi, yoksa ekipteki ilk o sağlayıcı üyesi."""
    team = [a for a in config.get("apis", []) if a.get("status") == "ok" and a.get("providerName") == provider]
    if ai and any(a["id"] == ai["id"] for a in team):
        return ai.get("key", "").strip()
    return team[0].get("key", "").strip() if team else None


def stt_member(config: dict) -> dict | None:
    """Ses tanıma için kullanılacak üye: ekipteki ilk OpenAI, yoksa Groq, yoksa Gemini."""
    team = [a for a in config.get("apis", []) if a.get("status") == "ok"]
    for prov in providers.STT_ORDER:
        for a in team:
            if a.get("providerName") == prov:
                return a
    return None


TONE_INSTRUCTIONS = {
    "resmi": "Ciddi ve profesyonel bir tonla konuş.",
    "samimi": "Sıcak, samimi ve doğal bir tonla konuş.",
    "esprili": "Neşeli, enerjik ve hafif esprili bir tonla konuş.",
    "kisa": "Net, kendinden emin ve kısa konuş.",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "AIEkip/1.0"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    # --- yanıt yardımcıları ---
    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    # --- Ses tanıma: gövde ham WAV baytlarıdır ---
    def handle_stt(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= 15 * 1024 * 1024:
            return self.send_json({"error": "Ses kaydı boş veya çok büyük."}, 400)
        wav = self.rfile.read(length)
        config = store.load() or default_config()
        member = stt_member(config)
        if not member:
            return self.send_json({"error": "Sesle konuşmak için ekipte doğrulanmış bir OpenAI, Groq veya Gemini anahtarı gerekli."}, 400)
        names = [a["name"] for a in config["apis"] if a.get("status") == "ok"]
        try:
            text = providers.transcribe(member["providerName"], member.get("key", "").strip(), wav,
                                        model_hint=member.get("model", ""), names=names)
        except providers.ProviderError as exc:
            return self.send_json({"error": str(exc)}, 502)
        self.send_json({"text": text, "engine": member["providerName"]})

    # --- Akışlı cevap: metin parça parça gönderilir; hata/model değişimi \x00 ile işaretlenir ---
    def handle_reply_stream(self, data):
        config = store.load() or default_config()
        ai = next((a for a in config["apis"] if a["id"] == data.get("id") and a.get("status") == "ok"), None)
        if not ai:
            return self.send_json({"error": "üye bulunamadı"}, 404)
        private, mode = bool(data.get("private")), data.get("mode", "")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        out = []

        def write(t):
            self.wfile.write(t.encode("utf-8"))
            self.wfile.flush()

        try:
            try:
                if ai.get("providerName") == providers.DEMO:
                    for word in re.findall(r"\S+\s*", demo_reply(ai, config, private, mode)):
                        out.append(word); write(word); time.sleep(0.03)
                else:
                    args, model = build_request(ai, config, private, mode)
                    try:
                        for piece in providers.chat_stream(model=model, **args):
                            out.append(piece); write(piece)
                    except providers.ProviderError as exc:
                        if out or not getattr(exc, "not_found", False):
                            raise
                        text, new_model = produce_reply(ai, config, private, mode)  # model kaldırılmış: yenisiyle
                        out = [text]; write(text)
                        if new_model:
                            write("\x00MODEL:" + new_model)
            except providers.ProviderError as exc:
                write("\x00ERR:" + str(exc))
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass  # kullanıcı söze girdi / akış iptal edildi
        finally:
            text = "".join(out).strip()
            if text:
                meeting.add(ai["name"], text, ai["id"], ai["id"] if private else None)

    # --- Dosya paylaşımı: gövde ham dosya baytlarıdır, adı X-Filename başlığında ---
    def handle_file(self):
        from urllib.parse import unquote
        length = int(self.headers.get("Content-Length") or 0)
        name = Path(unquote(self.headers.get("X-Filename") or "dosya")).name[:120]
        if not 0 < length <= extras.MAX_UPLOAD:
            return self.send_json({"error": "Dosya boş veya çok büyük (en fazla 20 MB)."}, 400)
        body = self.rfile.read(length)
        try:
            doc = extras.read_document(name, body)
        except extras.DocError as exc:
            return self.send_json({"error": str(exc)}, 400)
        meeting.add_document(doc)
        self.send_json({"doc": {"name": doc["name"], "kind": doc["kind"], "info": doc["info"]}, "docs": meeting.doc_list()})

    def handle_avatar_upload(self):
        from urllib.parse import unquote
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= 10 * 1024 * 1024:
            return self.send_json({"error": "Resim boş veya çok büyük (en fazla 10 MB)."}, 400)
        body = self.rfile.read(length)
        raw = Path(unquote(self.headers.get("X-Filename") or "resim.jpg")).name
        stem = re.sub(r"[^\w\-]+", "-", Path(raw).stem, flags=re.UNICODE).strip("-")[:40] or "resim"
        try:
            import io
            from PIL import Image, ImageOps
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(body))).convert("RGB")
        except Exception:  # noqa: BLE001
            return self.send_json({"error": "Bu dosya bir resim olarak açılamadı."}, 400)
        img.thumbnail((768, 768))
        AVATAR_DIR.mkdir(exist_ok=True)
        path, n = AVATAR_DIR / f"{stem}.jpg", 2
        while path.exists():
            path, n = AVATAR_DIR / f"{stem}-{n}.jpg", n + 1
        img.save(path, "JPEG", quality=90)
        self.send_json({"file": path.name})

    # --- GET ---
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/config":
            self.send_json(store.load() or default_config())
        elif path == "/api/meetings":
            self.send_json({"meetings": list_meetings()})
        elif path == "/api/memory":
            self.send_json(memory.load())
        elif path == "/api/usage":
            self.send_json({**providers.usage.snapshot(), "exhausted": providers.exhausted_list()})
        elif path == "/api/avatars":
            files = sorted(f.name for f in AVATAR_DIR.glob("*") if f.suffix.lower() in extras.IMAGE_EXT) if AVATAR_DIR.exists() else []
            self.send_json({"files": files})
        elif path.startswith("/avatar/"):
            from urllib.parse import unquote
            f = safe_avatar(unquote(path[len("/avatar/"):]))
            if not f:
                return self.send_json({"error": "resim bulunamadı"}, 404)
            ctype = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}.get(f.suffix.lower(), "image/jpeg")
            self.send_bytes(f.read_bytes(), ctype)
        elif path == "/api/screen/preview":
            shot = capture_screen() if meeting.screen_on else None
            if not shot:
                return self.send_json({"error": "ekran paylaşılmıyor"}, 404)
            self.send_bytes(shot, "image/jpeg")
        elif path == "/api/meta":
            self.send_json({"maxAi": MAX_AI, "roles": ROLES, "tones": TONES})
        elif path == "/api/voices":
            config = store.load() or default_config()
            stt = stt_member(config)
            self.send_json({"openaiAvailable": bool(openai_tts_key(config)), "openaiVoices": providers.OPENAI_VOICES,
                            "geminiAvailable": bool(provider_key(config, providers.GEMINI)),
                            "geminiVoices": providers.GEMINI_VOICES,
                            "sttEngine": stt.get("providerName") if stt else None})
        else:
            self.send_json({"error": "bulunamadı"}, 404)

    # --- POST ---
    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/stt":
            return self.handle_stt()
        if path == "/api/meeting/file":
            return self.handle_file()
        if path == "/api/avatars/upload":
            return self.handle_avatar_upload()
        try:
            data = self.read_json()
        except json.JSONDecodeError:
            return self.send_json({"error": "geçersiz JSON"}, 400)

        if path == "/api/config":
            data["apis"] = data.get("apis", [])[:MAX_AI]
            store.save(data)
            self.send_json({"ok": True})

        elif path == "/api/verify":
            self.send_json(verify_key(data.get("key", ""), data.get("provider", "auto")))

        elif path == "/api/meeting/start":
            config = store.load() or default_config()
            team = [a for a in config["apis"] if a.get("status") == "ok"]
            engine.rr = 0
            if data.get("resumeId"):
                # Kayıtlı bir toplantıya kaldığı yerden devam et
                if not meeting.load(data["resumeId"]):
                    return self.send_json({"error": "Kayıtlı toplantı bulunamadı."}, 404)
                history = [{"speaker": s, "text": t, "aiId": a, "to": to} for s, t, a, to in meeting.transcript]
                return self.send_json({"greetings": [], "history": history, "title": meeting.title, "id": meeting.id,
                                       "docs": meeting.doc_list()})
            meeting.reset(config.get("topic", ""))
            greetings = [{"id": a["id"], "text": engine.greet(a)} for a in team]  # selamlar API harcamaz
            for a, g in zip(team, greetings):
                meeting.add(a["name"], g["text"], a["id"])
            self.send_json({"greetings": greetings})

        elif path == "/api/meeting/message":
            # Kullanıcı mesajını kaydet ve kimlerin cevap vereceğini döndür
            message = (data.get("message") or "").strip()
            if not message:
                return self.send_json({"error": "mesaj boş"}, 400)
            config = store.load() or default_config()
            team = [a for a in config["apis"] if a.get("status") == "ok"]
            meeting.last_user_message = message
            cam = data.get("camera")
            if cam:  # mesaj anındaki kamera karesi (base64 JPEG)
                try:
                    import base64
                    meeting.camera = (base64.b64decode(cam.split(",")[-1]), time.time())
                except ValueError:
                    pass
            to = data.get("to") if any(a["id"] == data.get("to") for a in team) else None
            if to:  # özel mesaj: sadece o üye görür ve cevaplar
                meeting.add("Kullanıcı", message, None, to)
                return self.send_json({"responders": [to], "private": True})
            meeting.add("Kullanıcı", message)
            responders = engine.choose_responders(message, team, config.get("replyMode", "one"))
            self.send_json({"responders": [a["id"] for a in responders]})

        elif path == "/api/meeting/reply_stream":
            return self.handle_reply_stream(data)

        elif path == "/api/meeting/hands":
            config = store.load() or default_config()
            team = [a for a in config["apis"] if a.get("status") == "ok"]
            self.send_json({"ids": meeting.hands(team)})

        elif path == "/api/meeting/file/delete":
            meeting.remove_document(data.get("name", ""))
            self.send_json({"docs": meeting.doc_list()})

        elif path == "/api/memory":
            mem = memory.load()
            act = data.get("action")
            if act == "toggle":
                mem["enabled"] = bool(data.get("enabled"))
            elif act == "delete":
                i = data.get("index")
                if isinstance(i, int) and 0 <= i < len(mem["items"]):
                    mem["items"].pop(i)
            elif act == "clear":
                mem["items"] = []
            elif act == "add" and (data.get("text") or "").strip():
                memory.save(mem)
                memory.add([data["text"]])
                mem = memory.load()
            memory.save(mem)
            self.send_json(mem)

        elif path == "/api/memory/learn":
            try:
                added = learn_memory(store.load() or default_config())
            except providers.ProviderError as exc:
                return self.send_json({"error": str(exc), "added": []})
            self.send_json({"added": added, **memory.load()})

        elif path == "/api/screen":
            meeting.screen_on = bool(data.get("on"))
            hide_window_from_capture(False)  # eski sürümden açık kalmış gizleme varsa kaldır
            if meeting.screen_on:
                global _screen_cache
                _screen_cache = None
            ok = capture_screen() is not None if meeting.screen_on else True
            self.send_json({"on": meeting.screen_on, "ok": ok})

        elif path == "/api/camera/off":
            meeting.camera = None
            self.send_json({"ok": True})

        elif path == "/api/meetings/delete":
            f = meeting_file(data.get("id", ""))
            if f and f.exists():
                f.unlink()
            self.send_json({"meetings": list_meetings()})

        elif path == "/api/meetings/rename":
            f = meeting_file(data.get("id", ""))
            title = (data.get("title") or "").strip()[:80]
            if f and f.exists() and title:
                d = json.loads(f.read_text(encoding="utf-8"))
                d["title"] = title
                f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
                if meeting.id == d["id"]:
                    meeting.title = title
            self.send_json({"meetings": list_meetings()})

        elif path == "/api/meeting/next":
            # Yapay zekalar kendi aralarında konuşurken sıradaki üye
            config = store.load() or default_config()
            team = [a for a in config["apis"] if a.get("status") == "ok"]
            nxt = meeting.next_speaker(team)
            self.send_json({"id": nxt["id"] if nxt else None})

        elif path == "/api/meeting/reply":
            # Tek bir üyenin cevabını üret (gerçek API veya demo)
            config = store.load() or default_config()
            ai = next((a for a in config["apis"] if a["id"] == data.get("id") and a.get("status") == "ok"), None)
            if not ai:
                return self.send_json({"error": "üye bulunamadı"}, 404)
            try:
                text, new_model = produce_reply(ai, config)
            except providers.ProviderError as exc:
                return self.send_json({"error": str(exc)})
            meeting.add(ai["name"], text, ai["id"])
            self.send_json({"text": text, "modelChanged": new_model})

        elif path == "/api/tts":
            # Bir üyenin metnini doğal sesle seslendir: Gemini sesi (WAV) veya OpenAI sesi (MP3)
            config = store.load() or default_config()
            ai = next((a for a in config["apis"] if a["id"] == data.get("id")), None)
            text = (data.get("text") or "").strip()[:4000]
            if not ai or not text:
                return self.send_json({"error": "üye veya metin eksik"}, 400)
            if ai.get("voice") in providers.GEMINI_VOICES:
                gkey = provider_key(config, providers.GEMINI, ai)
                if not gkey:
                    return self.send_json({"error": "Gemini sesi için ekipte doğrulanmış bir Gemini anahtarı gerekli."}, 400)
                try:
                    return self.send_bytes(cached_tts(ai["voice"], text, lambda: providers.tts_gemini(gkey, ai["voice"], text)), "audio/wav")
                except providers.ProviderError as exc:
                    return self.send_json({"error": str(exc), "rateLimited": getattr(exc, "rate_limited", False)},
                                          429 if getattr(exc, "rate_limited", False) else 502)
            key = openai_tts_key(config, ai)
            if not key:
                return self.send_json({"error": "Doğal ses için ekipte doğrulanmış bir OpenAI anahtarı gerekli."}, 400)
            try:
                audio = providers.tts_openai(
                    key, ai.get("voice", "alloy"), text,
                    instructions="Türkçe konuş. " + TONE_INSTRUCTIONS.get(ai.get("tone"), ""),
                    speed=ai.get("rate", 1.0),
                )
            except providers.ProviderError as exc:
                return self.send_json({"error": str(exc)}, 502)
            self.send_bytes(audio, "audio/mpeg")

        else:
            self.send_json({"error": "bulunamadı"}, 404)


def cached_tts(voice: str, text: str, make) -> bytes:
    """Aynı ses + aynı cümle daha önce üretildiyse diskten anında ver (selamlaşmalar her toplantıda
    aynıdır); yoksa üret ve sakla. Hem bekleme süresini hem de API kotasını korur."""
    import hashlib
    name = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest() + ".wav"
    path = TTS_CACHE_DIR / name
    if path.exists():
        return path.read_bytes()
    audio = make()
    try:
        TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio)
        files = sorted(TTS_CACHE_DIR.glob("*.wav"), key=lambda f: f.stat().st_mtime)
        for old in files[:-TTS_CACHE_MAX]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
    return audio


def setup_output():
    """Konsolsuz (pythonw) açılışta çıktıları data/app.log dosyasına yaz."""
    if sys.stdout is None or sys.stderr is None:
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        log = open(DATA_FILE.parent / "app.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    for stream in (sys.stdout, sys.stderr):  # Türkçe karakterler bazı Windows konsollarında hata vermesin
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass


APP_WINDOW = None  # masaüstü penceresi (ekran paylaşımında görüntüden gizlemek için)


def hide_window_from_capture(hide: bool) -> bool:
    """Uygulama penceresini ekran görüntülerinden gizle / tekrar göster (sadece asistanlara kare alınırken).
    Pencere simge durumundaysa zaten görüntüde yoktur; o zaman bir şey yapmaz ve False döner."""
    if APP_WINDOW is None or sys.platform != "win32":
        return False
    try:
        import ctypes
        from System import Action  # pythonnet: pencerenin kendi iş parçacığında çağrılmalı
        hwnd = APP_WINDOW.native.Handle.ToInt64()
        if hide and ctypes.windll.user32.IsIconic(hwnd):
            return False
        APP_WINDOW.native.Invoke(Action(lambda: ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11 if hide else 0)))
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"Pencere ekran görüntüsünden gizlenemedi: {exc}")
        return False


def dark_title_bar(window):
    """Windows 10/11'de pencerenin başlık çubuğunu koyu yap (uygulamanın koyu temasıyla uyumlu)."""
    try:
        import ctypes
        hwnd = window.native.Handle.ToInt64()
        on = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (yeni / eski Windows sürümleri)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                break
        # Başlık çubuğunun hemen yenilenmesi için çerçeveyi yeniden çizdir
        ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0020)
    except Exception as exc:  # noqa: BLE001 — sadece görünüm, hata önemli değil
        print(f"Koyu başlık çubuğu ayarlanamadı: {exc}")


def allow_media_permissions(window, base_url: str):
    """Sadece kendi yerel sayfamız için mikrofon/kamera iznini otomatik ver (WebView2).
    Böylece her açılışta izin penceresi çıkmaz; başka adreslere izin verilmez."""
    if sys.platform != "win32":
        return
    global APP_WINDOW
    window.events.loaded.wait(30)
    APP_WINDOW = window
    dark_title_bar(window)
    try:
        from System import Action  # pythonnet
        from Microsoft.Web.WebView2.Core import CoreWebView2PermissionKind as Kind
        from Microsoft.Web.WebView2.Core import CoreWebView2PermissionState as PState

        allowed = {Kind.Microphone, Kind.Camera}

        def on_permission(sender, args):
            if str(args.Uri).startswith(base_url) and args.PermissionKind in allowed:
                args.State = PState.Allow

        def attach():
            window.native.browser.webview.CoreWebView2.PermissionRequested += on_permission

        window.native.Invoke(Action(attach))
        print("Mikrofon/kamera izni yerel sayfa için otomatik verildi.")
    except Exception as exc:  # izin verilemezse WebView2 kendi soru penceresini gösterir
        print(f"Medya izni otomatik ayarlanamadı: {exc}")


def run_window(url: str, server: ThreadingHTTPServer):
    """Uygulamayı kendi masaüstü penceresinde aç (Windows'ta Edge WebView2 motoru)."""
    import webview  # pywebview

    webview.settings["ALLOW_DOWNLOADS"] = False
    window = webview.create_window(
        "AI Ekip Toplantısı",
        url,
        width=1280,
        height=820,
        min_size=(960, 640),
        maximized=True,  # ekranı doldurarak açılır
        background_color="#0f1117",
        text_select=True,
    )
    webview.start(allow_media_permissions, (window, url))  # pencere kapanana kadar bekler
    print("Pencere kapandı, sunucu durduruluyor…")
    server.shutdown()


def main():
    parser = argparse.ArgumentParser(description="AI Ekip Toplantısı")
    parser.add_argument("--port", type=int, default=0, help="sunucu portu (varsayılan: boş bir port seçilir)")
    parser.add_argument("--browser", action="store_true", help="masaüstü penceresi yerine tarayıcıda aç")
    parser.add_argument("--server-only", action="store_true", help="sadece sunucuyu çalıştır, pencere açma")
    args = parser.parse_args()
    setup_output()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"AI Ekip Toplantısı sunucusu: {url}")

    if args.browser or args.server_only:
        if args.browser:
            threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nKapatılıyor…")
        finally:
            server.server_close()
        return

    # Varsayılan: sunucu arka planda, arayüz kendi penceresinde
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run_window(url, server)
    except Exception as exc:  # pencere açılamazsa konsolsuz modda da kullanıcı görsün
        import traceback
        traceback.print_exc()
        show_error(f"Uygulama penceresi açılamadı:\n{exc}\n\n"
                   "Tarayıcıda açmak için: baslat.bat --browser\n"
                   "Ayrıntılar: data\\app.log")
    finally:
        server.server_close()


def show_error(message: str):
    print(message)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "AI Ekip Toplantısı", 0x10)


if __name__ == "__main__":
    main()
