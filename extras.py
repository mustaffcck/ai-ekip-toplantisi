"""
AI Ekip Toplantısı — yardımcı özellikler
- Belge okuma: PDF, Word (.docx), PowerPoint (.pptx), metin/kod dosyaları ve resimler
- Kalıcı hafıza: toplantılardan öğrenilen, kullanıcı ve projeleri hakkındaki kalıcı bilgiler
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import zipfile
from pathlib import Path

MAX_DOC_CHARS = 15000      # tek belgeden modele gönderilecek en fazla karakter
MAX_TOTAL_DOC_CHARS = 40000
MAX_UPLOAD = 20 * 1024 * 1024
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".css", ".js", ".ts", ".py", ".java",
            ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".php", ".rb", ".sql", ".yaml", ".yml", ".ini", ".log", ".bat",
            ".sh", ".ps1", ".kt", ".swift", ".vue", ".jsx", ".tsx", ".toml", ".cfg", ".srt"}


class DocError(Exception):
    pass


# ---------------------------------------------------------------------------
# Belge okuma
# ---------------------------------------------------------------------------
def read_document(name: str, data: bytes) -> dict:
    """Yüklenen dosyayı modele gönderilebilir hâle getir.
    Dönen: {"name", "kind": "text"|"image", "text"?, "image"?(JPEG bayt), "info"}"""
    if not data:
        raise DocError("Dosya boş.")
    if len(data) > MAX_UPLOAD:
        raise DocError("Dosya çok büyük (en fazla 20 MB).")
    ext = Path(name).suffix.lower()
    if ext in IMAGE_EXT:
        return {"name": name, "kind": "image", "image": _to_jpeg(data), "info": "resim"}
    if ext == ".pdf":
        text, pages = _pdf_text(data)
        info = f"{pages} sayfa"
        if not re.sub(r"\[Sayfa \d+\]", "", text).strip():
            raise DocError("PDF'ten metin okunamadı (taranmış/resim PDF olabilir). Sayfaların ekran görüntüsünü resim olarak paylaşabilirsiniz.")
    elif ext == ".docx":
        text, info = _docx_text(data), "Word belgesi"
    elif ext == ".pptx":
        text, slides = _pptx_text(data)
        info = f"{slides} slayt"
    elif ext in TEXT_EXT or _looks_text(data):
        text, info = _decode(data), "metin"
    else:
        raise DocError(f"'{ext or name}' türündeki dosyalar desteklenmiyor. PDF, Word, PowerPoint, metin/kod dosyası veya resim paylaşabilirsiniz.")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    truncated = len(text) > MAX_DOC_CHARS
    if truncated:
        text = text[:MAX_DOC_CHARS] + "\n[… belge uzun olduğu için kısaltıldı]"
        info += ", kısaltıldı"
    count = f"{len(text):,}".replace(",", ".")  # Türkçe binlik ayırıcı
    return {"name": name, "kind": "text", "text": text, "info": f"{info}, {count} karakter"}


def _to_jpeg(data: bytes, max_side: int = 1600) -> bytes:
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise DocError("Resim açılamadı.") from exc
    img = img.convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _pdf_text(data: bytes) -> tuple[str, int]:
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        parts = []
        for i, page in enumerate(reader.pages):
            parts.append(f"[Sayfa {i + 1}]\n{page.extract_text() or ''}")
            if sum(len(p) for p in parts) > MAX_DOC_CHARS * 2:
                break
        return "\n".join(parts), len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        raise DocError(f"PDF okunamadı: {exc}") from exc


def _xml_text(xml: str, para_tag: str, text_tag: str) -> str:
    xml = re.sub(rf"</{para_tag}>", "\n", xml)
    out, line = [], []
    for m in re.finditer(rf"<{text_tag}(?:\s[^>]*)?>([^<]*)</{text_tag}>|\n", xml):
        if m.group(0) == "\n":
            out.append("".join(line)); line = []
        else:
            line.append(m.group(1))
    out.append("".join(line))
    import html
    return html.unescape("\n".join(l for l in out if l.strip()))


def _docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return _xml_text(z.read("word/document.xml").decode("utf-8", "replace"), "w:p", "w:t")
    except Exception as exc:  # noqa: BLE001
        raise DocError(f"Word belgesi okunamadı: {exc}") from exc


def _pptx_text(data: bytes) -> tuple[str, int]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                            key=lambda n: int(re.search(r"(\d+)", n).group(1)))
            parts = [f"[Slayt {i + 1}]\n" + _xml_text(z.read(n).decode("utf-8", "replace"), "a:p", "a:t")
                     for i, n in enumerate(slides)]
            return "\n".join(parts), len(slides)
    except Exception as exc:  # noqa: BLE001
        raise DocError(f"PowerPoint okunamadı: {exc}") from exc


def _looks_text(data: bytes) -> bool:
    sample = data[:4000]
    return b"\x00" not in sample and len(sample.decode("utf-8", "ignore")) > len(sample) * 0.9


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def docs_prompt(docs: list[dict]) -> str:
    """Paylaşılan metin belgelerini modele verilecek tek bir bölüm hâline getir (sınırlı uzunlukta)."""
    texts = [d for d in docs if d.get("kind") == "text"]
    if not texts:
        return ""
    out, total = [], 0
    for d in reversed(texts):  # en son paylaşılanlar öncelikli
        chunk = d["text"][: max(0, MAX_TOTAL_DOC_CHARS - total)]
        if not chunk:
            break
        out.append(f"--- {d['name']} ---\n{chunk}")
        total += len(chunk)
    return "Toplantıda paylaşılan belgeler (soru sorulursa bunlara dayanarak cevap ver):\n" + "\n\n".join(reversed(out))


# ---------------------------------------------------------------------------
# Kalıcı hafıza
# ---------------------------------------------------------------------------
class Memory:
    """data/hafiza.json: {"enabled": bool, "items": [{"text", "ts"}]} — toplantılar arasında kalıcı."""

    MAX_ITEMS = 40

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data.setdefault("enabled", True)
        data.setdefault("items", [])
        return data

    def save(self, data: dict):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)

    def prompt(self) -> str:
        data = self.load()
        if not data["enabled"] or not data["items"]:
            return ""
        return ("Önceki toplantılardan kullanıcı ve projeleri hakkında hatırladıkların (gerektiğinde doğal şekilde kullan):\n"
                + "\n".join(f"- {i['text']}" for i in data["items"]))

    def add(self, texts: list[str]) -> list[str]:
        data = self.load()
        known = {self._key(i["text"]) for i in data["items"]}
        added = []
        for t in texts:
            t = t.strip(" -•*\t").strip()
            if 4 <= len(t) <= 300 and self._key(t) not in known:
                data["items"].append({"text": t, "ts": time.time()})
                known.add(self._key(t))
                added.append(t)
        data["items"] = data["items"][-self.MAX_ITEMS:]
        self.save(data)
        return added

    @staticmethod
    def _key(t: str) -> str:
        return re.sub(r"\W+", "", t.lower())


LEARN_PROMPT = (
    "Aşağıda bir toplantı dökümü ve şu anki hafıza var. Dökümden, kullanıcı ve projeleri hakkında GELECEKTEKİ "
    "toplantılarda hatırlanması faydalı olacak KALICI bilgileri çıkar: kullanıcının adı, işi, hedefleri, tercihleri, "
    "üzerinde çalıştığı projeler, alınan önemli kararlar. Sohbetin geçici ayrıntılarını, selamlaşmaları ve hafızada "
    "zaten olanları yazma. Her bilgiyi ayrı satırda kısa bir Türkçe cümle olarak yaz (en fazla 6 satır). "
    "Yeni kalıcı bilgi yoksa sadece YOK yaz."
)


def parse_learned(text: str) -> list[str]:
    if re.fullmatch(r"\s*YOK\.?\s*", text or "", re.I):
        return []
    lines = [re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", l).strip() for l in (text or "").splitlines()]
    return [l for l in lines if l and l.upper() != "YOK"][:6]
