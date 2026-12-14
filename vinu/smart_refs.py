"""Smart prompt preprocessing: keyboard layout auto-fix, person/character recognition,
and automatic internet reference photo lookup + visual quality selection for ProGen.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
import html as html_lib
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
_MAX_CACHED_REFS = 150
_CACHE_SCHEMA_VERSION = 7
_REFS_PER_PERSON = 3

_WATERMARK_DOMAINS = (
    "alamy.com", "shutterstock.com", "istockphoto.com", "depositphotos.com",
    "123rf.com", "dreamstime.com", "gettyimages.", "vecteezy.com", "freepik.com",
    "stock.adobe.com", "pond5.com", "bigstockphoto.com", "agefotostock.com",
    "stablediffusionweb.com", "lexica.art", "civitai.com", "openart.ai",
    "seaart.ai", "tensor.art", "craiyon.com", "prompthero.com",
    "wbbasket.ru", "wildberries.ru", "ozon.ru", "ozone.ru", "aliexpress.", "avito.ru",
)

_PROGEN_WIKI_UA = f"ProGen/{APP_VERSION} (https://github.com/woutype/ProGen; reference lookup)"

_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
_BING_LOCK = threading.Lock()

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
    "Q5",          # human
    "Q95074",      # fictional character
    "Q15632617",   # fictional human
    "Q15773347",   # film character
    "Q15773317",   # television character
    "Q21191270",   # television series character
    "Q15711870",   # animated character
    "Q28020127",   # animated film character
    "Q1114461",    # comics character
    "Q80447738",   # anime character
    "Q115537581",  # manga character
    "Q1569167",    # video game character
    "Q3297186",    # video game protagonist
    "Q3658341",    # literary character
    "Q4271324",    # mythical character
    "Q21070568",   # human who may be fictional
    "Q21070598",   # human whose existence is disputed
    "Q13002315",   # superhero
    "Q189760",     # fictional robot / android
    "Q24334299",   # fictional animal
    "Q30061417",   # mascot
    "Q178885",     # deity
    "Q22989102",   # Greek deity
})

# English description keywords that also confirm a recognizable person/character on Wikidata
_ENTITY_DESC_RE = re.compile(
    r"\b("
    r"character|superhero|supervillain|villain|protagonist|mascot|pokemon|pokémon|"
    r"rapper|singer|musician|songwriter|actor|actress|politician|president|prime minister|"
    r"streamer|youtuber|blogger|influencer|footballer|athlete|boxer|fighter|basketball|tennis|"
    r"billionaire|entrepreneur|businessman|director|comedian|producer|dj|model|artist|painter|"
    r"writer|author|scientist|astronaut|cosmonaut|emperor|king|queen|prince|princess|ruler"
    r")\b",
    re.IGNORECASE,
)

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
    """A recognized person or character with 1..3 verified multi-angle local reference photos."""

    qid: str
    original_span: str
    canonical_en: str
    description_en: str
    ref_image_path: str
    ref_image_paths: list[str] = field(default_factory=list)
    role_noun: str = "person"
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
    return [(phrase, lang) for _, phrase, lang in candidates[:14]]


def _http_get_bytes(
    url: str,
    timeout: float = 5.5,
    headers: dict[str, str] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, bytes]:
    """Perform a fast HTTPS GET without slow multi-retry curl fallbacks."""
    from vinu.client import _http_request

    is_wiki = any(d in url.lower() for d in ("wikipedia.org", "wikidata.org", "wikimedia.org"))
    req_headers = {
        "User-Agent": _PROGEN_WIKI_UA if is_wiki else _BROWSER_UA,
        "Accept": "*/*",
    }
    if headers:
        req_headers.update(headers)
    # Wikimedia strictly requires a compliant bot User-Agent (blocks spoofed browser UAs with 429)
    if is_wiki:
        req_headers["User-Agent"] = _PROGEN_WIKI_UA
    return _http_request(
        url,
        method="GET",
        headers=req_headers,
        timeout=timeout,
        retries=0,
        cancel_event=cancel_event,
        allow_curl_fallback=False,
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


def _russian_nominative_variants(phrase: str) -> list[str]:
    """Generate Russian nominative-case candidates for inflected names (e.g. 'путином' -> 'путин')."""
    words = phrase.split()
    if not words or not any(re.search(r"[А-Яа-яЁё]", w) for w in words):
        return []

    def _stem_word(w: str) -> list[str]:
        low = w.lower()
        if len(low) < 5 or not re.fullmatch(r"[а-яё-]+", low):
            return [w]
        out: list[str] = []
        # Instrumental / dative / genitive / prepositional endings for Russian names & surnames
        rules = (
            ("овым", "ов"), ("евым", "ев"), ("иным", "ин"), ("ским", "ский"), ("цким", "цкий"),
            ("овой", "ова"), ("евой", "ева"), ("иной", "ина"), ("ской", "ская"),
            ("овом", "ов"), ("евом", "ев"), ("ином", "ин"),
            ("ом", ""), ("ем", ""), ("ём", ""), ("ым", ""), ("им", ""),
            ("ой", "а"), ("ей", "я"), ("ою", "а"), ("ею", "я"),
            ("ам", ""), ("ям", ""), ("ами", ""), ("ями", ""), ("ах", ""), ("ях", ""),
            ("у", ""), ("ю", ""), ("а", ""), ("я", ""), ("е", ""), ("и", ""),
        )
        for suf, rep in rules:
            if low.endswith(suf) and len(low) - len(suf) >= 3:
                cand = w[: len(w) - len(suf)] + rep
                if cand.lower() != low and cand not in out:
                    out.append(cand)
        return out or [w]

    variants: list[str] = []
    if len(words) == 1:
        for v in _stem_word(words[0]):
            if v.lower() != phrase.lower():
                variants.append(v)
    else:
        stemmed_lists = [_stem_word(w)[:2] for w in words]
        first_combo = " ".join(sl[0] for sl in stemmed_lists)
        if first_combo.lower() != phrase.lower():
            variants.append(first_combo)
        # Also try stemming only the last word (e.g. "Слава Марлоу" / "Владимиром Путиным")
        last_only = " ".join(words[:-1] + [stemmed_lists[-1][0]])
        if last_only.lower() != phrase.lower() and last_only not in variants:
            variants.append(last_only)
    return variants[:3]


def _search_wikidata_person(
    phrase: str,
    lang: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Resolve a candidate phrase via Wikidata to verify it is a person/character."""
    queries_to_try: list[tuple[str, str]] = [(phrase, lang)]
    if lang == "ru":
        for norm_p in _russian_nominative_variants(phrase):
            queries_to_try.append((norm_p, "ru"))
    queries_to_try.append((phrase, "en" if lang != "en" else "ru"))

    qids: list[str] = []
    seen_q: set[str] = set()

    for q_phrase, slang in queries_to_try:
        qs = urllib.parse.urlencode(
            {
                "action": "wbsearchentities",
                "search": q_phrase,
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

        descs = ent.get("descriptions") or {}
        desc_en = str((descs.get("en") or {}).get("value") or "").strip()

        is_human = "Q5" in instance_qids
        is_known_entity = bool(instance_qids & _PERSON_INSTANCE_QIDS) or bool(
            desc_en and _ENTITY_DESC_RE.search(desc_en)
        )
        if not is_known_entity:
            continue

        labels = ent.get("labels") or {}
        en_label = str((labels.get("en") or {}).get("value") or "").strip()
        ru_label = str((labels.get("ru") or {}).get("value") or "").strip()
        canonical_en = en_label or ru_label or phrase

        # Extract P21 (sex or gender) for neutral scene role anchors that prevent celebrity CLIP bleeding
        role_noun = "person" if is_human else "character"
        if is_human:
            for cl in (claims.get("P21") or []):
                try:
                    gid = cl["mainsnak"]["datavalue"]["value"]["id"]
                    if gid in ("Q6581097", "Q2449503"):
                        role_noun = "man"
                        break
                    if gid in ("Q6581072", "Q1052281"):
                        role_noun = "woman"
                        break
                except (KeyError, TypeError):
                    continue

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
            "is_human": is_human,
            "role_noun": role_noun,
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


_BAD_TITLE_WORDS = (
    " x ", " feat", " ft.", " vs ", "type beat", "ableton", "fl studio",
    "collage", "meme", "мем", "коллаж", "обложка", "cover", "wallpaper",
    "sunglasses", "очках", "концерт", "concert", "live ",
)


def _is_clean_card_title(title: str) -> bool:
    low = f" {title.lower()} "
    return not any(w in low for w in _BAD_TITLE_WORDS)


def _dhash_64(img: Image.Image) -> int:
    """Compute a 64-bit difference hash to deduplicate near-identical cropped portraits."""
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = list(small.getdata())
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[base + col] > px[base + col + 1] else 0)
    return bits


def _hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _matches_entity_name(text: str, name_tokens: list[str]) -> bool:
    """Ensure a search result title/URL actually mentions the target person/character."""
    if not name_tokens:
        return True
    low = text.lower()
    return any(tok in low for tok in name_tokens)


def _is_clean_image_url(url: str) -> bool:
    low = url.lower()
    if not low.startswith("http"):
        return False
    if any(dom in low for dom in _WATERMARK_DOMAINS):
        return False
    if any(bad in low for bad in (".svg", ".gif", "logo", "icon", "placeholder", "avatar_default")):
        return False
    return True


def _search_yandex_portrait_urls(
    query: str,
    cancel_event: threading.Event | None = None,
    limit: int = 10,
    is_human: bool = True,
) -> list[str]:
    """Search Yandex Images with native neural face filter (type=face) for crisp unobstructed portraits."""
    queries = (
        (f"{query} лицо крупный план без очков", f"{query} портрет крупный план")
        if is_human
        else (f"{query} персонаж портрет крупный план",)
    )
    urls: list[str] = []
    seen: set[str] = set()
    for q_str in queries:
        params: dict[str, str] = {"text": q_str}
        if is_human:
            params["type"] = "face"
        qs = urllib.parse.urlencode(params)
        try:
            status, raw = _http_get_bytes(
                f"https://yandex.ru/images/search?{qs}",
                timeout=5.5,
                headers={
                    "User-Agent": _BROWSER_UA,
                    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
                },
                cancel_event=cancel_event,
            )
            if status != 200 or not raw:
                continue
            txt = html_lib.unescape(raw.decode("utf-8", errors="ignore"))
            raw_urls = re.findall(r'"img_href"\s*:\s*"(https?://[^"\\]+)"', txt)
            for u in raw_urls:
                clean = u.strip()
                if not _is_clean_image_url(clean) or clean in seen:
                    continue
                seen.add(clean)
                urls.append(clean)
                if len(urls) >= limit:
                    return urls
        except Exception:
            continue
        if len(urls) >= 6:
            break
    return urls


def _search_tvmaze_portrait_urls(
    canonical_en: str,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    """Query official public TVMaze People API for verified actor/celebrity portraits."""
    qs = urllib.parse.urlencode({"q": canonical_en})
    try:
        status, raw = _http_get_bytes(
            f"https://api.tvmaze.com/search/people?{qs}",
            timeout=4.5,
            headers={"Accept": "application/json"},
            cancel_event=cancel_event,
        )
        if status != 200 or not raw:
            return []
        arr = json.loads(raw.decode("utf-8", errors="ignore"))
        if not isinstance(arr, list):
            return []
        urls: list[str] = []
        target_low = canonical_en.lower()
        for entry in arr[:3]:
            person = (entry.get("person") or {}) if isinstance(entry, dict) else {}
            pname = str(person.get("name") or "").strip().lower()
            if pname != target_low:
                continue
            img_obj = person.get("image") or {}
            if isinstance(img_obj, dict):
                orig = str(img_obj.get("original") or img_obj.get("medium") or "").strip()
                if orig.startswith("http"):
                    urls.append(orig)
        return urls
    except Exception:
        return []


def _search_wikimedia_commons_urls(
    query: str,
    name_tokens: list[str],
    cancel_event: threading.Event | None = None,
    limit: int = 6,
) -> list[str]:
    """Search Wikimedia Commons File namespace for verified portrait photos matching the entity."""
    qs = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrnamespace": 6,
            "gsrlimit": max(limit * 3, 14),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": 900,
            "format": "json",
        }
    )
    try:
        data = _http_get_json(
            f"https://commons.wikimedia.org/w/api.php?{qs}",
            timeout=5.5,
            cancel_event=cancel_event,
        )
        pages = (data.get("query") or {}).get("pages") or {}
        urls: list[str] = []
        if isinstance(pages, dict):
            for page in pages.values():
                if not isinstance(page, dict):
                    continue
                title = str(page.get("title") or "")
                tlow = title.lower()
                if not _matches_entity_name(tlow, name_tokens):
                    continue
                if any(bad in tlow for bad in ("logo", "signature", "autograph", "concert", "stage", "guitar", "album", "cover")):
                    continue
                infos = page.get("imageinfo") or []
                if not infos or not isinstance(infos[0], dict):
                    continue
                info = infos[0]
                mime = str(info.get("mime") or "").lower()
                if not mime.startswith(("image/jpeg", "image/png", "image/webp")):
                    continue
                u = str(info.get("thumburl") or info.get("url") or "").strip()
                if u.startswith("http") and u not in urls:
                    urls.append(u)
                    if len(urls) >= limit:
                        break
        return urls
    except Exception:
        return []


def _search_bing_portrait_urls(
    query: str,
    name_tokens: list[str],
    cancel_event: threading.Event | None = None,
    limit: int = 8,
    is_human: bool = True,
) -> list[tuple[str, str]]:
    """Search Bing Images and return (murl, fallback_turl) pairs with strict name-relevance check."""
    headers = {"User-Agent": _BROWSER_UA}
    if is_human:
        queries = (
            (f"{query} portrait", ""),
            (f"{query} photo", ""),
        )
    else:
        queries = ((f"{query} character portrait", ""),)

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with _BING_LOCK:
        for q_str, qft in queries:
            params: dict[str, Any] = {"q": q_str, "form": "HDRSC2", "first": 1}
            if qft:
                params["qft"] = qft
            qs = urllib.parse.urlencode(params)
            try:
                status, raw = _http_get_bytes(
                    f"https://www.bing.com/images/search?{qs}",
                    timeout=6.5,
                    headers=headers,
                    cancel_event=cancel_event,
                )
                if status != 200 or not raw:
                    continue
                html_text = raw.decode("utf-8", errors="ignore")
                card_blobs = re.findall(r"\{&quot;[^{}]*?&quot;murl&quot;:[^{}]*?\}", html_text)
                for blob in card_blobs:
                    try:
                        card = json.loads(html_lib.unescape(blob))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(card, dict):
                        continue
                    u = str(card.get("murl") or "").strip()
                    turl = str(card.get("turl") or "").strip()
                    title = str(card.get("t") or "")
                    purl = str(card.get("purl") or "")
                    if not _is_clean_image_url(u) or u in seen:
                        continue
                    if not _is_clean_card_title(title):
                        continue
                    if not _matches_entity_name(f"{title} {purl} {u}", name_tokens):
                        continue
                    seen.add(u)
                    pairs.append((u, turl))
                    if len(pairs) >= limit:
                        break
                if len(pairs) >= 3:
                    break
            except Exception:
                continue
        time.sleep(0.12)
    return pairs


def _portrait_face_metrics(rgb_img: Image.Image) -> tuple[float, float, float, float, float, float]:
    """Compute (skin_ratio, symmetry, dark_bg_ratio, visor_sunglass_score, lr_skin_balance, bottom_skin) on 96x96."""
    small = rgb_img.resize((96, 96), Image.Resampling.BILINEAR)
    ycbcr = small.convert("YCbCr")
    all_px = list(ycbcr.getdata())
    dark_bg_ratio = sum(1 for y, _, _ in all_px if y < 20) / max(len(all_px), 1)

    def _is_skin(p: tuple[int, int, int]) -> bool:
        y, cb, cr = p
        return y > 48 and 77 <= cb <= 127 and 133 <= cr <= 173

    # Upper-center face oval region
    crop = ycbcr.crop((22, 10, 74, 66))
    pixels = list(crop.getdata())
    skin_ratio = sum(1 for p in pixels if _is_skin(p)) / max(len(pixels), 1)

    # Bottom torso strip (close-up clothed portraits have low bottom_skin; shirtless concert shots have high)
    bot_px = list(ycbcr.crop((18, 76, 78, 95)).getdata())
    bottom_skin = sum(1 for p in bot_px if _is_skin(p)) / max(len(bot_px), 1)

    # Left-vs-right skin balance (frontal faces have balanced L/R skin; side profiles & mic-occluded faces do not)
    left_box = list(ycbcr.crop((24, 14, 48, 62)).getdata())
    right_box = list(ycbcr.crop((48, 14, 72, 62)).getdata())
    l_skin = sum(1 for p in left_box if _is_skin(p)) / max(len(left_box), 1)
    r_skin = sum(1 for p in right_box if _is_skin(p)) / max(len(right_box), 1)
    lr_skin_balance = min(l_skin, r_skin) / max(l_skin, r_skin, 0.01)

    # Horizontal symmetry of luminance in upper-center face box
    gray_small = small.convert("L")
    gray_crop = gray_small.crop((22, 12, 74, 64))
    flipped = ImageOps.mirror(gray_crop)
    g1 = list(gray_crop.getdata())
    g2 = list(flipped.getdata())
    mean_diff = sum(abs(a - b) for a, b in zip(g1, g2)) / max(len(g1), 1)
    symmetry = max(0.0, 1.0 - (mean_diff / 80.0))

    # Sliding horizontal eye-band scan (y=16..42) to catch BOTH dark sunglasses/visors AND tinted/colored glasses
    forehead = list(ycbcr.crop((30, 8, 66, 18)).getdata())
    forehead_skin = sum(1 for p in forehead if _is_skin(p)) / max(len(forehead), 1)
    lower_face = list(ycbcr.crop((30, 42, 66, 64)).getdata())
    lower_skin = sum(1 for p in lower_face if _is_skin(p)) / max(len(lower_face), 1)
    max_dark_band = 0.0
    max_tinted_band = 0.0
    for y0 in range(16, 42, 3):
        strip_ycbcr = list(ycbcr.crop((26, y0, 70, y0 + 8)).getdata())
        strip_dark = sum(1 for y, _, _ in strip_ycbcr if y < 56) / max(len(strip_ycbcr), 1)
        strip_skin = sum(1 for p in strip_ycbcr if _is_skin(p)) / max(len(strip_ycbcr), 1)
        if strip_skin < 0.24 and strip_dark > max_dark_band:
            max_dark_band = strip_dark
        if lower_skin >= 0.24 and forehead_skin >= 0.18 and strip_skin < 0.16:
            # Non-skin colored/tinted glasses band sandwiched between skin forehead and skin cheeks
            tinted = min(1.0, (lower_skin - strip_skin) * 1.85)
            if tinted > max_tinted_band:
                max_tinted_band = tinted
    dark_visor = max_dark_band * (1.40 if lower_skin >= 0.20 else 0.85)
    visor_score = max(dark_visor, max_tinted_band)

    return skin_ratio, symmetry, dark_bg_ratio, visor_score, lr_skin_balance, bottom_skin


def _analyze_and_prepare_reference(
    raw_bytes: bytes, *, is_human: bool = True
) -> tuple[float, Image.Image] | None:
    """Validate an image as a clean frontal portrait/character reference and compute a quality score."""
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

    skin, symmetry, dark_bg, visor_score, lr_balance, bottom_skin = _portrait_face_metrics(rgb)
    # Score components:
    # 1. Resolution (capped at 1024px)
    res_score = min(1.0, min(w, h) / 640.0) * 1.8
    # 2. Portrait/square aspect preference (ideal ~0.75..1.05)
    aspect_score = max(0.0, 1.4 - abs(ratio - 0.85) * 1.3)
    # 3. Skin-tone, symmetry & obstruction checks (humans vs non-human fictional characters)
    if is_human:
        if 0.12 <= skin <= 0.68:
            skin_score = 2.6 - abs(skin - 0.34) * 2.5
        else:
            skin_score = -1.2
        sym_score = max(0.0, (symmetry - 0.50) * 8.0) + (lr_balance * 1.8)
        profile_penalty = max(0.0, (0.55 - symmetry) * 12.0) + max(0.0, (0.60 - lr_balance) * 7.5)
        sunglass_penalty = max(0.0, (visor_score - 0.32) * 10.5)
        torso_penalty = max(0.0, (bottom_skin - 0.28) * 5.0)
    else:
        skin_score = 1.8
        sym_score = symmetry * 1.6
        profile_penalty = 0.0
        sunglass_penalty = 0.0
        torso_penalty = 0.0
    # 4. Sharpness bonus
    sharp_score = min(1.2, edge_mean / 22.0)
    # 5. Penalty only for pitch-black concert voids (allow clean dark studio portraits)
    concert_penalty = max(0.0, (dark_bg - 0.42) * 4.0)

    total_score = (
        res_score + aspect_score + skin_score + sym_score + sharp_score
        - profile_penalty - concert_penalty - sunglass_penalty - torso_penalty
    )

    # Normalize portrait to a skin-centered 768x768 square so ComfyUI ImageBatch & CLIP-ViT-H
    # always frame the complete face (even in low-framed selfies) and never mismatch batch sizes.
    side = min(w, h)
    if h > w:
        nav = rgb.resize((48, 64), Image.Resampling.BILINEAR).convert("YCbCr")
        nav_px = list(nav.getdata())
        wy_sum = 0.0
        w_tot = 0.0
        for idx_p, (yv, cbv, crv) in enumerate(nav_px):
            if is_human and yv > 48 and 77 <= cbv <= 127 and 133 <= crv <= 173:
                row_y = (idx_p // 48) / 63.0
                # Weight upper-middle face skin higher than torso skin
                wt = 1.4 if row_y < 0.78 else 0.4
                wy_sum += row_y * wt
                w_tot += wt
        cy_frac = (wy_sum / w_tot) if w_tot >= 12.0 else 0.38
        ideal_center_y = int(round(max(0.28, min(0.76, cy_frac - 0.03)) * h))
        y_off = max(0, min(h - side, ideal_center_y - (side // 2)))
        rgb = rgb.crop((0, y_off, side, y_off + side))
    elif w > h:
        x_off = (w - side) // 2
        rgb = rgb.crop((x_off, 0, x_off + side, side))
    target_px = min(768, side)
    if rgb.size != (target_px, target_px):
        rgb = rgb.resize((target_px, target_px), Image.Resampling.LANCZOS)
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


def _fetch_best_portraits(
    entity: dict[str, Any],
    cancel_event: threading.Event | None = None,
    max_refs: int = _REFS_PER_PERSON,
) -> tuple[list[str], str] | None:
    """Download, analyze, and cache up to 3 best multi-angle portrait photos for a Wikidata entity."""
    qid = entity["qid"]
    canonical_en = entity["canonical_en"]
    ru_label = str(entity.get("ru_label") or "").strip()
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", qid) or "item"
    meta_path = AUTO_REFS_DIR / f"{safe_id}.json"

    # 1. Check fresh disk cache (must match current schema version)
    if meta_path.is_file():
        try:
            age = time.time() - meta_path.stat().st_mtime
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                age < _CACHE_TTL_SECONDS
                and int(meta.get("schema", 1)) >= _CACHE_SCHEMA_VERSION
            ):
                cached_files = [
                    str(p)
                    for p in (meta.get("files") or [])
                    if p and Path(p).is_file() and Path(p).stat().st_size > 4000
                ]
                if cached_files:
                    return cached_files[:max_refs], str(meta.get("source") or "cache")
        except Exception:
            pass

    # Build strict name-relevance tokens (EN + RU last/full tokens of len >= 4)
    name_tokens: list[str] = []
    for raw_name in (canonical_en, ru_label):
        for tok in re.findall(r"[A-Za-zА-Яа-яЁё0-9]{4,}", raw_name.lower()):
            if tok not in name_tokens:
                name_tokens.append(tok)

    is_human = bool(entity.get("is_human", True))
    candidate_urls: list[tuple[str, str, str]] = []  # (source, url, fallback_url)
    seen_urls: set[str] = set()

    def _add_cand(src: str, u: str, fb: str = "") -> None:
        if u and u not in seen_urls:
            seen_urls.add(u)
            candidate_urls.append((src, u, fb))

    # Query Yandex Images (type=face), TVMaze, Bing, and Wikimedia Commons in parallel
    ya_query = ru_label if (ru_label and re.search(r"[А-Яа-яЁё]", ru_label)) else canonical_en
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_yandex = ex.submit(_search_yandex_portrait_urls, ya_query, cancel_event, 9, is_human)
        f_tvmaze = ex.submit(_search_tvmaze_portrait_urls, canonical_en, cancel_event) if is_human else None
        f_bing_en = ex.submit(_search_bing_portrait_urls, canonical_en, name_tokens, cancel_event, 6, is_human)
        f_wmc = ex.submit(_search_wikimedia_commons_urls, canonical_en, name_tokens, cancel_event, 5)

        for u in (f_yandex.result() or []):
            _add_cand("web_face", u)
        if f_tvmaze is not None:
            for u in (f_tvmaze.result() or []):
                _add_cand("web_face", u)
        for murl, turl in (f_bing_en.result() or []):
            _add_cand("web_face", murl, turl)
        for u in (f_wmc.result() or []):
            _add_cand("wikimedia_search", u)

    # Wikidata P18 as additional verified fallback candidate
    p18 = entity.get("p18_filename") or ""
    if p18 and not p18.lower().endswith((".svg", ".gif", ".ogv", ".webm", ".pdf")):
        encoded = urllib.parse.quote(p18.replace(" ", "_"))
        _add_cand(
            "wikimedia",
            f"https://commons.wikimedia.org/wiki/Special:FilePath/{encoded}?width=900",
        )

    # Wikipedia pageimages fallback if still sparse
    if len(candidate_urls) < 3:
        for wlang, key in (("en", "enwiki"), ("ru", "ruwiki")):
            title = entity.get(key) or ""
            if title:
                url = _wiki_pageimage_url(wlang, title, cancel_event=cancel_event)
                if url:
                    _add_cand(f"{wlang}wiki", url)
                    break

    if not candidate_urls:
        return None

    # Download (with browser User-Agent + Bing CDN turl fallback!) and score up to 14 candidates in parallel
    dl_headers = {"User-Agent": _BROWSER_UA}

    def _dl_and_score(item: tuple[str, str, str]) -> tuple[float, str, Image.Image] | None:
        source, url, fallback_url = item
        if cancel_event and cancel_event.is_set():
            return None
        raw = b""
        for try_url in (url, fallback_url):
            if not try_url:
                continue
            try:
                status, data_bytes = _http_get_bytes(
                    try_url, timeout=5.5, headers=dl_headers, cancel_event=cancel_event
                )
                if status == 200 and data_bytes and len(data_bytes) >= 4000:
                    raw = data_bytes
                    break
            except Exception:
                continue
        if not raw:
            return None
        analyzed = _analyze_and_prepare_reference(raw, is_human=is_human)
        if not analyzed:
            return None
        score, rgb_img = analyzed
        if source == "web_face":
            score += 1.4
        return score, source, rgb_img

    scored: list[tuple[float, str, Image.Image]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for res in ex.map(_dl_and_score, candidate_urls[:14]):
            if res is not None:
                scored.append(res)

    if not scored:
        return None

    scored.sort(key=lambda x: x[0], reverse=True)
    # Pick top max_refs genuinely different angles (deduplicated via 64-bit perceptual dHash)
    chosen: list[tuple[float, str, Image.Image]] = []
    chosen_hashes: list[int] = []
    for sc, src, img in scored:
        h = _dhash_64(img)
        if any(_hamming_dist(h, prev_h) <= 10 for prev_h in chosen_hashes):
            continue
        chosen_hashes.append(h)
        chosen.append((sc, src, img))
        if len(chosen) >= max_refs:
            break
    if not chosen and scored:
        chosen.append(scored[0])

    try:
        AUTO_REFS_DIR.mkdir(parents=True, exist_ok=True)
        saved_paths: list[str] = []
        for idx_c, (_, _, rgb_img) in enumerate(chosen):
            out_p = AUTO_REFS_DIR / f"{safe_id}_{idx_c}.png"
            rgb_img.save(out_p, format="PNG")
            saved_paths.append(str(out_p))
        top_score, top_source, _ = chosen[0]
        meta_path.write_text(
            json.dumps(
                {
                    "schema": _CACHE_SCHEMA_VERSION,
                    "qid": qid,
                    "canonical_en": canonical_en,
                    "source": top_source,
                    "score": round(top_score, 2),
                    "files": saved_paths,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        _prune_auto_ref_cache()
        return saved_paths, top_source
    except OSError:
        return None


def resolve_prompt_people(
    prompt: str,
    *,
    fetch_refs: bool = True,
    max_people: int = 4,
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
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
                    role_noun=str(ent.get("role_noun") or "person"),
                    source="wikidata",
                )
            )
        return result

    names_preview = ", ".join(ent["canonical_en"] for _, ent in deduped)
    if on_stage:
        on_stage(f"Загрузка референсов: {names_preview}...")

    # Fetch and analyze multi-angle portraits (up to 3 per person) in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_people) as ex:
        futs = [
            (phrase, ent, ex.submit(_fetch_best_portraits, ent, cancel_event, _REFS_PER_PERSON))
            for phrase, ent in deduped
        ]
        for phrase, ent, fut in futs:
            try:
                fetched = fut.result()
            except Exception:
                fetched = None
            ref_paths, src = fetched if fetched else ([], "wikidata")
            result.people.append(
                ResolvedPerson(
                    qid=ent["qid"],
                    original_span=phrase,
                    canonical_en=ent["canonical_en"],
                    description_en=ent["description_en"],
                    ref_image_path=ref_paths[0] if ref_paths else "",
                    ref_image_paths=ref_paths,
                    role_noun=str(ent.get("role_noun") or "person"),
                    source=src,
                )
            )

    return result
