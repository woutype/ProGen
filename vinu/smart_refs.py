"""Smart prompt preprocessing: keyboard layout auto-fix, person/character recognition,
and automatic internet reference photo lookup + visual quality selection for ProGen.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from io import BytesIO
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
import urllib.parse

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

from vinu.config import DATA_DIR
from vinu.version import APP_VERSION

AUTO_REFS_DIR = DATA_DIR / "auto_refs"
_CACHE_TTL_SECONDS = 14 * 24 * 3600  # 14 days
_MAX_CACHED_REFS = 80

# Standard Russian ЙЦУКЕН <-> English QWERTY keyboard maps
_RU_CHARS = "йцукенгшщзхъфывапролджэячсмитьбюЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮ"
_EN_CHARS = "qwertyuiop[]asdfghjkl;'zxcvbnm,.QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>"
_RU_TO_EN = str.maketrans(_RU_CHARS, _EN_CHARS)
_EN_TO_RU = str.maketrans(_EN_CHARS, _RU_CHARS)

_CYRILLIC_WORD_RE = re.compile(r"[А-Яа-яЁё]{4,}")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{4,}")
_RU_VOWELS = frozenset("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
_EN_VOWELS = frozenset("aeiouyAEIOUY")

# Common English & Russian bigrams for layout scoring
_COMMON_EN_BIGRAMS = frozenset({
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or",
    "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng", "se", "ha",
    "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri", "ro", "ic", "ne",
    "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si", "om", "ur", "mo", "ge",
    "sh", "rn", "la", "el", "lo", "no", "wa", "na", "ni", "ta", "ke", "ko", "mi",
    "pa", "pe", "po", "pr", "tr", "br", "cr", "dr", "fr", "gr", "rg", "ht", "ns",
    "ck", "sk", "sp", "sw", "pl", "bl", "cl", "fl", "gl", "sl", "ow", "aw", "ew",
})
_COMMON_RU_BIGRAMS = frozenset({
    "ст", "но", "то", "на", "ен", "ов", "ни", "ра", "во", "ко", "ро", "ан", "ос",
    "по", "пр", "ре", "ол", "ер", "от", "ор", "не", "ал", "та", "ет", "ел", "ло",
    "го", "ри", "ин", "од", "ла", "ка", "ом", "ли", "те", "де", "ле", "ве", "ва",
    "ме", "за", "ил", "да", "ис", "со", "мо", "ми", "ма", "ви", "до", "пе", "се",
    "си", "па", "ря", "ша", "ди", "ит", "ав", "ар", "ас", "ат", "ем", "ес", "ие",
    "ий", "им", "ия", "ой", "ок", "он", "оп", "ог", "об", "уж", "ук", "ул", "ум",
    "ун", "ур", "ус", "ут", "че", "чи", "ще", "ши", "жи", "же", "зн", "зд", "ск",
    "сл", "см", "сн", "сп", "ср", "св", "тр", "тв", "кр", "кл", "кн", "гр", "гл",
    "бр", "бл", "вр", "вл", "вн", "вс", "др", "дл", "дн", "дв", "зв", "кр", "мн",
})
# Bigrams that essentially never occur in valid Russian words
_IMPOSSIBLE_RU_BIGRAMS = frozenset({
    "ьщ", "ьш", "ьч", "ьж", "ьц", "ьй", "ьы", "ьъ", "ъщ", "ъш", "ъч", "ъж",
    "ъц", "ъй", "ъы", "ъь", "щк", "щп", "щт", "щф", "щх", "щц", "щч", "щш",
    "йщ", "йъ", "йы", "йь", "ыь", "ыъ", "ыы", "ыщ", "укт", "ыре", "еук",
})

# Wikidata P31 (instance of) QIDs representing real people or recognizable characters
_PERSON_INSTANCE_QIDS = frozenset({
    "Q5",         # human
    "Q95074",     # fictional character
    "Q15632617",  # fictional human
    "Q15773347",  # film character
    "Q15773317",  # television character
    "Q1114461",   # comics character
    "Q80447738",  # anime character
    "Q1569167",   # video game character
    "Q3658341",   # literary character
    "Q4271324",   # mythical character
    "Q21070568",  # human who may be fictional
    "Q21070598",  # human whose existence is disputed
    "Q13002315",  # superhero
})

# Common Russian & English words that are NOT person names
_STOPWORDS = frozenset({
    # Russian prepositions, conjunctions, pronouns, common scene/photo words
    "и", "в", "во", "на", "с", "со", "к", "ко", "по", "о", "об", "от", "до", "из",
    "за", "у", "для", "про", "при", "под", "над", "без", "через", "между", "перед",
    "после", "около", "вокруг", "рядом", "возле", "вместе", "напротив", "сзади",
    "спереди", "слева", "справа", "вверху", "внизу", "внутри", "снаружи",
    "а", "но", "да", "или", "либо", "что", "чтобы", "как", "когда", "где", "куда",
    "если", "то", "же", "ли", "бы", "не", "ни", "вот", "тут", "там", "здесь",
    "это", "этот", "эта", "эти", "тот", "та", "те", "весь", "вся", "все", "всё",
    "он", "она", "оно", "они", "мы", "вы", "я", "ты", "его", "её", "ее", "их",
    "ему", "ей", "им", "ним", "ней", "ними", "себя", "свой", "мой", "твой", "наш",
    "сидит", "стоит", "идет", "идёт", "бежит", "лежит", "смотрит", "держит",
    "улыбается", "смеется", "смеётся", "играет", "поет", "поёт", "танцует",
    "летит", "едет", "плывет", "плывёт", "читает", "пишет", "говорит", "работает",
    "гуляет", "спит", "ест", "пьет", "пьёт", "носит", "одет", "одета", "одежда",
    "верхом", "лошадь", "лошади", "конь", "коне", "коня", "собака", "кот", "кошка",
    "машина", "машине", "авто", "мотоцикл", "велосипед", "самолет", "самолёт",
    "лес", "лесу", "поле", "море", "пляж", "пляже", "горы", "горах", "город",
    "городе", "улица", "улице", "дом", "доме", "комната", "комнате", "офис",
    "сцена", "сцене", "концерт", "концерте", "студия", "студии", "парк", "парке",
    "небо", "облака", "солнце", "луна", "ночь", "ночью", "день", "днем", "днём",
    "утро", "утром", "вечер", "вечером", "закат", "рассвет", "дождь", "снег",
    "зима", "лето", "весна", "осень", "огонь", "вода", "свет", "тень", "фон", "фоне",
    "фото", "фотография", "портрет", "картина", "рисунок", "арт", "стиль", "стиле",
    "кадр", "кино", "фильм", "съемка", "съёмка", "камера", "крупный", "план",
    "реалистичный", "реалистичное", "реалистичная", "красивый", "красивая",
    "большой", "маленький", "старый", "новый", "молодой", "черный", "чёрный",
    "белый", "красный", "синий", "зеленый", "зелёный", "желтый", "жёлтый",
    "золотой", "темный", "тёмный", "светлый", "яркий", "высокий", "низкий",
    "человек", "мужчина", "женщина", "девушка", "парень", "ребенок", "ребёнок",
    "мальчик", "девочка", "люди", "друзья", "друг", "подруга", "костюм", "костюме",
    "куртка", "куртке", "футболка", "платье", "очки", "очках", "шляпа", "кепка",
    "сделай", "нарисуй", "создай", "сгенерируй", "покажи", "измени", "поменяй",
    "добавь", "убери", "удали", "исправь", "улучши", "пожалуйста", "очень", "просто",
    "руки", "руках", "лицо", "глаза", "волосы", "голова", "тело", "ноги",
    # English stopwords & common scene/photo words
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "up", "about", "into", "over", "after", "next", "near",
    "beside", "behind", "front", "left", "right", "under", "between", "through",
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had",
    "do", "does", "did", "will", "would", "can", "could", "should", "may", "might",
    "he", "she", "it", "they", "we", "you", "i", "him", "her", "them", "his", "its",
    "their", "my", "your", "our", "this", "that", "these", "those", "here", "there",
    "sitting", "standing", "walking", "running", "riding", "holding", "looking",
    "smiling", "laughing", "playing", "singing", "dancing", "wearing", "lying",
    "horse", "dog", "cat", "car", "bike", "forest", "field", "beach", "sea", "ocean",
    "mountain", "mountains", "city", "street", "house", "room", "office", "stage",
    "concert", "studio", "park", "sky", "sun", "moon", "night", "day", "sunset",
    "rain", "snow", "winter", "summer", "fire", "water", "light", "shadow",
    "photo", "photograph", "portrait", "picture", "image", "painting", "drawing",
    "art", "style", "cinematic", "realistic", "photorealistic", "detailed", "sharp",
    "focus", "lens", "camera", "shot", "closeup", "close", "full", "body", "face",
    "man", "woman", "girl", "boy", "person", "people", "men", "women", "guy",
    "suit", "jacket", "shirt", "dress", "glasses", "hat", "black", "white", "red",
    "blue", "green", "yellow", "gold", "dark", "bright", "big", "small", "young",
    "old", "beautiful", "handsome", "make", "draw", "create", "generate", "show",
    "change", "add", "remove", "fix", "edit", "background", "natural", "lighting",
})


@dataclass
class ResolvedPerson:
    """A recognized person or character with a verified local reference photo."""

    qid: str
    original_span: str
    canonical_en: str
    description_en: str
    ref_image_path: str
    source: str = "wikimedia"


@dataclass
class ResolvedPromptResult:
    """Output of smart prompt analysis & internet reference resolution."""

    original_prompt: str
    cleaned_prompt: str
    layout_fixed: bool = False
    people: list[ResolvedPerson] = field(default_factory=list)


def _bigram_score(word: str, table: frozenset[str]) -> float:
    low = word.lower()
    if len(low) < 2:
        return 0.0
    hits = sum(1 for i in range(len(low) - 1) if low[i : i + 2] in table)
    return hits / (len(low) - 1)


def _should_convert_ru_to_en(token: str) -> str | None:
    """Detect English word accidentally typed on Russian keyboard layout (e.g. Ьщкпутыреукт -> Morgenshtern)."""
    mapped = token.translate(_RU_TO_EN)
    # Must map strictly to ASCII letters (no stray punctuation like [] ; ' , .)
    if not mapped.isascii() or not mapped.isalpha():
        return None

    low_ru = token.lower()
    low_en = mapped.lower()

    en_vowels = sum(1 for c in low_en if c in _EN_VOWELS)
    if en_vowels == 0:
        return None

    en_score = _bigram_score(low_en, _COMMON_EN_BIGRAMS)
    ru_score = _bigram_score(low_ru, _COMMON_RU_BIGRAMS)

    # Strong red flags that the Cyrillic string is NOT a Russian word:
    starts_impossible = low_ru[0] in ("ь", "ъ", "ы")
    has_impossible_bg = any(bg in low_ru for bg in _IMPOSSIBLE_RU_BIGRAMS)
    ru_vowels = sum(1 for c in low_ru if c in _RU_VOWELS)

    if starts_impossible and en_score >= 0.25:
        return mapped
    if has_impossible_bg and en_score >= 0.30 and en_score > ru_score + 0.15:
        return mapped
    if ru_vowels == 0 and en_score >= 0.35:
        return mapped
    if len(token) >= 6 and ru_score < 0.10 and en_score >= 0.45:
        return mapped
    return None


def _should_convert_en_to_ru(token: str) -> str | None:
    """Detect Russian word accidentally typed on English keyboard layout."""
    mapped = token.translate(_EN_TO_RU)
    # Must map strictly to Cyrillic letters
    if not re.fullmatch(r"[А-Яа-яЁё]+", mapped):
        return None
    low_en = token.lower()
    low_ru = mapped.lower()
    if low_ru[0] in ("ь", "ъ", "ы"):
        return None
    if any(bg in low_ru for bg in _IMPOSSIBLE_RU_BIGRAMS):
        return None

    en_vowels = sum(1 for c in low_en if c in _EN_VOWELS)
    ru_vowels = sum(1 for c in low_ru if c in _RU_VOWELS)
    if ru_vowels == 0:
        return None

    en_score = _bigram_score(low_en, _COMMON_EN_BIGRAMS)
    ru_score = _bigram_score(low_ru, _COMMON_RU_BIGRAMS)

    if en_vowels == 0 and ru_score >= 0.35:
        return mapped
    if len(token) >= 6 and en_score < 0.08 and ru_score >= 0.45:
        return mapped
    return None


def fix_keyboard_layout(prompt: str) -> tuple[str, bool]:
    """Fix obvious wrong-keyboard-layout tokens (e.g. 'Ьщкпутыреукт' -> 'Morgenshtern')."""
    if not prompt or not prompt.strip():
        return prompt, False

    changed = False

    def _replace_ru(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        fixed = _should_convert_ru_to_en(tok)
        if fixed:
            changed = True
            return fixed
        return tok

    out = _CYRILLIC_WORD_RE.sub(_replace_ru, prompt)

    def _replace_en(match: re.Match[str]) -> str:
        nonlocal changed
        tok = match.group(0)
        fixed = _should_convert_en_to_ru(tok)
        if fixed:
            changed = True
            return fixed
        return tok

    out = _LATIN_WORD_RE.sub(_replace_en, out)
    return out, changed


def extract_candidate_phrases(prompt: str) -> list[tuple[str, str]]:
    """Extract ordered (phrase, lang_hint) candidates likely to be person/character names.

    Handles capitalized names, lowercase Latin names inside Russian text ('slava marlow'),
    and lowercase Russian names after stopword filtering.
    """
    # Split into clauses by punctuation
    clauses = re.split(r"[,.;:!?()\[\]{}\"\n/]+", prompt)
    candidates: list[tuple[int, str, str]] = []  # (priority, phrase, lang)
    seen_lower: set[str] = set()

    def _add(priority: int, phrase: str, lang: str) -> None:
        cleaned = re.sub(r"\s+", " ", phrase.strip(" -'\""))
        if len(cleaned) < 3:
            return
        key = cleaned.lower()
        if key in _STOPWORDS or key in seen_lower:
            return
        seen_lower.add(key)
        candidates.append((priority, cleaned, lang))

    has_cyrillic = bool(re.search(r"[А-Яа-яЁё]", prompt))

    for clause in clauses:
        tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9'-]*", clause)
        if not tokens:
            continue

        # Collect runs of non-stopword content tokens
        runs: list[list[str]] = []
        cur: list[str] = []
        for tok in tokens:
            low = tok.lower()
            if low in _STOPWORDS or len(tok) < 2 or tok.isdigit():
                if cur:
                    runs.append(cur)
                    cur = []
            else:
                cur.append(tok)
        if cur:
            runs.append(cur)

        for run in runs:
            # Prefer 2-word and 3-word phrases first (e.g. "Слава Марлоу", "slava marlow", "Elon Musk")
            if len(run) >= 2:
                for size in (3, 2):
                    if len(run) < size:
                        continue
                    for i in range(len(run) - size + 1):
                        sub = run[i : i + size]
                        # Don't mix Cyrillic and Latin inside one person name
                        is_lat = all(t.isascii() for t in sub)
                        is_cyr = all(not t.isascii() for t in sub)
                        if not (is_lat or is_cyr):
                            continue
                        phrase = " ".join(sub)
                        is_cap = any(t[0].isupper() for t in sub)
                        prio = 1 if (is_lat and has_cyrillic) or is_cap else 3
                        _add(prio, phrase, "en" if is_lat else "ru")

            for tok in run:
                if len(tok) < 3:
                    continue
                is_lat = tok.isascii()
                is_cap = tok[0].isupper()
                # Avoid false positives on short lowercase Russian nouns (e.g. "гор", "дом", "лес")
                if not is_cap and not is_lat and len(tok) < 5:
                    continue
                if is_lat and has_cyrillic:
                    prio = 2
                elif is_cap:
                    prio = 2
                else:
                    prio = 4
                _add(prio, tok, "en" if is_lat else "ru")

    candidates.sort(key=lambda x: (x[0], -len(x[1])))
    return [(phrase, lang) for _, phrase, lang in candidates[:8]]


def _http_get_bytes(
    url: str,
    timeout: float = 7.0,
    headers: dict[str, str] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes]:
    """Perform a lightweight HTTPS GET using ProGen's shared pooled client."""
    from vinu.client import _http_request

    req_headers = {
        "User-Agent": f"ProGen/{APP_VERSION} (https://github.com/woutype/ProGen; reference lookup)",
        "Accept": "*/*",
    }
    if headers:
        req_headers.update(headers)
    return _http_request(
        url,
        method="GET",
        headers=req_headers,
        timeout=timeout,
        retries=1,
        cancel_event=cancel_event,
    )


def _http_get_json(
    url: str,
    timeout: float = 6.0,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    status, raw = _http_get_bytes(
        url,
        timeout=timeout,
        headers={"Accept": "application/json"},
        cancel_event=cancel_event,
    )
    if status != 200 or not raw:
        return {}
    try:
        data = json.loads(raw.decode("utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _search_wikidata_person(
    phrase: str,
    lang: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Resolve a candidate phrase via Wikidata to verify it is a person/character."""
    search_langs = [lang, "en" if lang != "en" else "ru"]
    qids: list[str] = []
    seen_q: set[str] = set()

    for slang in search_langs:
        qs = urllib.parse.urlencode(
            {
                "action": "wbsearchentities",
                "search": phrase,
                "language": slang,
                "uselang": "en",
                "type": "item",
                "limit": 4,
                "format": "json",
            }
        )
        try:
            res = _http_get_json(
                f"https://www.wikidata.org/w/api.php?{qs}",
                timeout=5.5,
                cancel_event=cancel_event,
            )
        except Exception:
            continue
        for item in res.get("search") or []:
            if not isinstance(item, dict):
                continue
            qid = str(item.get("id") or "")
            if qid and qid not in seen_q:
                seen_q.add(qid)
                qids.append(qid)
        if qids:
            break

    if not qids:
        return None

    # Fetch claims (P31 instance of, P18 image), labels, descriptions, sitelinks in one call
    qs_ent = urllib.parse.urlencode(
        {
            "action": "wbgetentities",
            "ids": "|".join(qids[:4]),
            "props": "claims|labels|descriptions|sitelinks",
            "languages": "en|ru",
            "sitefilter": "enwiki|ruwiki",
            "format": "json",
        }
    )
    try:
        ent_res = _http_get_json(
            f"https://www.wikidata.org/w/api.php?{qs_ent}",
            timeout=6.0,
            cancel_event=cancel_event,
        )
    except Exception:
        return None

    entities = ent_res.get("entities")
    if not isinstance(entities, dict):
        return None

    for qid in qids[:4]:
        ent = entities.get(qid)
        if not isinstance(ent, dict):
            continue
        claims = ent.get("claims") or {}
        if not isinstance(claims, dict):
            continue

        # Verify P31 (instance of) is a human or recognizable fictional character
        p31_claims = claims.get("P31") or []
        instance_qids: set[str] = set()
        for cl in p31_claims:
            try:
                val_id = cl["mainsnak"]["datavalue"]["value"]["id"]
                if isinstance(val_id, str):
                    instance_qids.add(val_id)
            except (KeyError, TypeError):
                continue

        if not (instance_qids & _PERSON_INSTANCE_QIDS):
            continue

        labels = ent.get("labels") or {}
        en_label = str((labels.get("en") or {}).get("value") or "").strip()
        ru_label = str((labels.get("ru") or {}).get("value") or "").strip()
        canonical_en = en_label or ru_label or phrase

        descs = ent.get("descriptions") or {}
        desc_en = str((descs.get("en") or {}).get("value") or "").strip()

        # Extract P18 (Wikimedia Commons image filename)
        p18_filename = ""
        p18_claims = claims.get("P18") or []
        for cl in p18_claims:
            try:
                fn = cl["mainsnak"]["datavalue"]["value"]
                if isinstance(fn, str) and fn.strip():
                    p18_filename = fn.strip()
                    break
            except (KeyError, TypeError):
                continue

        sitelinks = ent.get("sitelinks") or {}
        enwiki = str((sitelinks.get("enwiki") or {}).get("title") or "").strip()
        ruwiki = str((sitelinks.get("ruwiki") or {}).get("title") or "").strip()

        # Sanity check: reject obscure historical figures with zero wiki pages when query was lowercase
        if not enwiki and not ruwiki and not p18_filename:
            continue

        return {
            "qid": qid,
            "canonical_en": canonical_en,
            "ru_label": ru_label,
            "description_en": desc_en,
            "p18_filename": p18_filename,
            "enwiki": enwiki,
            "ruwiki": ruwiki,
        }

    return None


def _wiki_pageimage_url(
    wiki_lang: str, title: str, cancel_event: threading.Event | None = None
) -> str | None:
    if not title:
        return None
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": title,
            "prop": "pageimages",
            "piprop": "thumbnail",
            "pithumbsize": 900,
            "format": "json",
            "redirects": 1,
        }
    )
    try:
        data = _http_get_json(
            f"https://{wiki_lang}.wikipedia.org/w/api.php?{qs}",
            timeout=5.0,
            cancel_event=cancel_event,
        )
        pages = (data.get("query") or {}).get("pages") or {}
        if isinstance(pages, dict):
            for page in pages.values():
                if isinstance(page, dict):
                    thumb = (page.get("thumbnail") or {}).get("source")
                    if isinstance(thumb, str) and thumb.startswith("http"):
                        return thumb
    except Exception:
        pass
    return None


def _search_bing_portrait_urls(
    query: str, cancel_event: threading.Event | None = None, limit: int = 5
) -> list[str]:
    """Fallback image search via Bing Images async endpoint for portraits."""
    qs = urllib.parse.urlencode(
        {
            "q": f"{query} portrait face photo",
            "first": 1,
            "count": max(limit * 2, 10),
            "qft": "+filterui:face-portrait+filterui:photo-photo",
        }
    )
    try:
        status, raw = _http_get_bytes(
            f"https://www.bing.com/images/async?{qs}",
            timeout=6.0,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-US,en;q=0.9,ru;q=0.8",
            },
            cancel_event=cancel_event,
        )
        if status != 200 or not raw:
            return []
        html_text = raw.decode("utf-8", errors="ignore")
        # Bing embeds direct image URLs in murl&quot;:&quot;https://...&quot;
        raw_urls = re.findall(r"murl&quot;:&quot;(https?://[^&]+?)&quot;", html_text)
        urls: list[str] = []
        seen: set[str] = set()
        for u in raw_urls:
            clean = urllib.parse.unquote(u)
            if clean in seen:
                continue
            low = clean.lower()
            if any(bad in low for bad in (".svg", ".gif", "logo", "icon", "placeholder")):
                continue
            seen.add(clean)
            urls.append(clean)
            if len(urls) >= limit:
                break
        return urls
    except Exception:
        return []


def _skin_ratio_upper_center(rgb_img: Image.Image) -> float:
    """Estimate fraction of human skin-tone pixels in the upper-center portrait region."""
    small = rgb_img.resize((96, 96), Image.Resampling.BILINEAR)
    ycbcr = small.convert("YCbCr")
    # Upper-center box (where a person's face typically sits in a portrait)
    crop = ycbcr.crop((20, 8, 76, 68))
    pixels = list(crop.getdata())
    if not pixels:
        return 0.0
    skin = 0
    for y, cb, cr in pixels:
        if y > 45 and 77 <= cb <= 127 and 133 <= cr <= 173:
            skin += 1
    return skin / len(pixels)


def _analyze_and_prepare_reference(raw_bytes: bytes) -> tuple[float, Image.Image] | None:
    """Validate an image as a clean human portrait reference and compute a quality score."""
    if not raw_bytes or len(raw_bytes) < 4000:
        return None
    try:
        with Image.open(BytesIO(raw_bytes)) as opened:
            img = ImageOps.exif_transpose(opened)
            w, h = img.size
            if w < 220 or h < 220:
                return None
            ratio = w / max(h, 1)
            if ratio < 0.45 or ratio > 2.2:
                return None

            # Reject transparent logos / cutouts
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                alpha = rgba.getchannel("A")
                alpha_mean = ImageStat.Stat(alpha).mean[0]
                if alpha_mean < 245:
                    return None

            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None

    # Reject flat/monochrome graphics
    stat = ImageStat.Stat(rgb)
    mean_std = sum(stat.stddev) / 3.0
    if mean_std < 18.0:
        return None

    # Sharpness / detail energy via edge filter on a normalized 256px preview
    thumb = rgb.copy()
    thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    edge_mean = ImageStat.Stat(thumb.convert("L").filter(ImageFilter.FIND_EDGES)).mean[0]
    if edge_mean < 2.5:
        return None

    skin = _skin_ratio_upper_center(rgb)
    # Score components:
    # 1. Resolution (capped at 1024px)
    res_score = min(1.0, min(w, h) / 640.0) * 2.0
    # 2. Portrait/square aspect preference (ideal ~0.75..1.05)
    aspect_score = max(0.0, 1.5 - abs(ratio - 0.85) * 1.4)
    # 3. Skin-tone presence in upper-center (sweet spot 0.12..0.60)
    if 0.08 <= skin <= 0.68:
        skin_score = 3.0 - abs(skin - 0.30) * 3.0
    else:
        skin_score = 0.2
    # 4. Sharpness bonus
    sharp_score = min(1.5, edge_mean / 22.0)

    total_score = res_score + aspect_score + skin_score + sharp_score

    # Resize cleanly so max dimension <= 1024px for fast ComfyUI upload
    if max(w, h) > 1024:
        rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return total_score, rgb


def _cache_paths(qid: str) -> tuple[Path, Path]:
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", qid) or "item"
    return AUTO_REFS_DIR / f"{safe_id}.png", AUTO_REFS_DIR / f"{safe_id}.json"


def _prune_auto_ref_cache() -> None:
    if not AUTO_REFS_DIR.is_dir():
        return
    try:
        pngs = sorted(
            AUTO_REFS_DIR.glob("*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_png in pngs[_MAX_CACHED_REFS:]:
            old_png.unlink(missing_ok=True)
            old_png.with_suffix(".json").unlink(missing_ok=True)
    except OSError:
        pass


def _fetch_best_portrait(
    entity: dict[str, Any],
    cancel_event: threading.Event | None = None,
) -> tuple[str, str] | None:
    """Download, analyze, and cache the best portrait photo for a Wikidata entity."""
    qid = entity["qid"]
    canonical_en = entity["canonical_en"]
    img_path, meta_path = _cache_paths(qid)

    # 1. Check fresh disk cache
    if img_path.is_file() and meta_path.is_file():
        try:
            age = time.time() - img_path.stat().st_mtime
            if age < _CACHE_TTL_SECONDS and img_path.stat().st_size > 4000:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return str(img_path), str(meta.get("source") or "cache")
        except Exception:
            pass

    candidate_urls: list[tuple[str, str]] = []  # (source, url)

    # Source A: Wikimedia Commons P18 (direct high-res portrait)
    p18 = entity.get("p18_filename") or ""
    if p18 and not p18.lower().endswith((".svg", ".gif", ".ogv", ".webm", ".pdf")):
        encoded = urllib.parse.quote(p18.replace(" ", "_"))
        candidate_urls.append(
            ("wikimedia", f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}?width=900")
        )

    # Source B: Wikipedia pageimages (enwiki / ruwiki)
    if not candidate_urls:
        for wlang, key in (("en", "enwiki"), ("ru", "ruwiki")):
            title = entity.get(key) or ""
            if title:
                url = _wiki_pageimage_url(wlang, title, cancel_event=cancel_event)
                if url:
                    candidate_urls.append((f"{wlang}wiki", url))
                    break

    # Source C: Bing portrait search fallback (crucial when Wikipedia has no photo)
    if len(candidate_urls) < 2:
        bing_urls = _search_bing_portrait_urls(canonical_en, cancel_event=cancel_event, limit=4)
        for u in bing_urls:
            candidate_urls.append(("web", u))

    if not candidate_urls:
        return None

    best_score = -1.0
    best_img: Image.Image | None = None
    best_source = "web"

    for source, url in candidate_urls[:5]:
        if cancel_event and cancel_event.is_set():
            return None
        try:
            status, raw = _http_get_bytes(url, timeout=6.5, cancel_event=cancel_event)
            if status != 200 or not raw:
                continue
            analyzed = _analyze_and_prepare_reference(raw)
            if not analyzed:
                continue
            score, rgb_img = analyzed
            # Slight bonus for verified Wikimedia portrait
            if source in ("wikimedia", "enwiki", "ruwiki"):
                score += 0.65
            if score > best_score:
                best_score = score
                best_img = rgb_img
                best_source = source
            # If Wikimedia portrait already scored very high, stop early for speed
            if source in ("wikimedia", "enwiki", "ruwiki") and score >= 5.2:
                break
        except Exception:
            continue

    if best_img is None:
        return None

    try:
        AUTO_REFS_DIR.mkdir(parents=True, exist_ok=True)
        best_img.save(img_path, format="PNG")
        meta_path.write_text(
            json.dumps(
                {
                    "qid": qid,
                    "canonical_en": canonical_en,
                    "source": best_source,
                    "score": round(best_score, 2),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _prune_auto_ref_cache()
        return str(img_path), best_source
    except OSError:
        return None


def resolve_prompt_people(
    prompt: str,
    *,
    fetch_refs: bool = True,
    max_people: int = 2,
    cancel_event: threading.Event | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> ResolvedPromptResult:
    """Fix wrong keyboard layout, recognize real people/characters, and fetch reference photos."""
    cleaned, layout_fixed = fix_keyboard_layout(prompt)
    result = ResolvedPromptResult(
        original_prompt=prompt,
        cleaned_prompt=cleaned,
        layout_fixed=layout_fixed,
    )
    if not cleaned.strip():
        return result

    candidates = extract_candidate_phrases(cleaned)
    if not candidates:
        return result

    if on_stage and fetch_refs:
        on_stage("Поиск и анализ людей в интернете...")

    # Query Wikidata in parallel for all candidate phrases
    matched_entities: list[tuple[str, dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(_search_wikidata_person, phrase, lang, cancel_event): phrase
            for phrase, lang in candidates
        }
        for fut in concurrent.futures.as_completed(fut_map):
            phrase = fut_map[fut]
            try:
                ent = fut.result()
                if ent:
                    matched_entities.append((phrase, ent))
            except Exception:
                continue

    if not matched_entities:
        return result

    # Deduplicate by QID, preferring longer original spans (e.g. "Слава Марлоу" over "Слава")
    # and preserve order of appearance in the prompt
    by_qid: dict[str, tuple[str, dict[str, Any]]] = {}
    for phrase, ent in matched_entities:
        qid = ent["qid"]
        prev = by_qid.get(qid)
        if prev is None or len(phrase) > len(prev[0]):
            by_qid[qid] = (phrase, ent)

    # Filter out overlapping shorter spans if a longer span already matched
    ordered = sorted(
        by_qid.values(),
        key=lambda item: (cleaned.lower().find(item[0].lower()), -len(item[0])),
    )
    deduped: list[tuple[str, dict[str, Any]]] = []
    used_spans_lower: list[str] = []
    for phrase, ent in ordered:
        pl = phrase.lower()
        if any(pl in existing or existing in pl for existing in used_spans_lower):
            continue
        used_spans_lower.append(pl)
        deduped.append((phrase, ent))
        if len(deduped) >= max_people:
            break

    # Replace matched spans in cleaned_prompt with canonical English names
    updated_prompt = cleaned
    for phrase, ent in deduped:
        canonical = ent["canonical_en"]
        if canonical and phrase.lower() != canonical.lower():
            updated_prompt = re.sub(
                re.escape(phrase),
                canonical,
                updated_prompt,
                count=1,
                flags=re.IGNORECASE,
            )
    result.cleaned_prompt = updated_prompt

    if not fetch_refs:
        for phrase, ent in deduped:
            result.people.append(
                ResolvedPerson(
                    qid=ent["qid"],
                    original_span=phrase,
                    canonical_en=ent["canonical_en"],
                    description_en=ent["description_en"],
                    ref_image_path="",
                    source="wikidata",
                )
            )
        return result

    names_preview = ", ".join(ent["canonical_en"] for _, ent in deduped)
    if on_stage:
        on_stage(f"Загрузка референсов: {names_preview}...")

    # Fetch and analyze portraits in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_people) as ex:
        futs = [
            (phrase, ent, ex.submit(_fetch_best_portrait, ent, cancel_event))
            for phrase, ent in deduped
        ]
        for phrase, ent, fut in futs:
            try:
                fetched = fut.result()
            except Exception:
                fetched = None
            ref_path, src = fetched if fetched else ("", "wikidata")
            result.people.append(
                ResolvedPerson(
                    qid=ent["qid"],
                    original_span=phrase,
                    canonical_en=ent["canonical_en"],
                    description_en=ent["description_en"],
                    ref_image_path=ref_path,
                    source=src,
                )
            )

    return result
