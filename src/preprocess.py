"""Text normalisation, tokenisation and input validation for the classifier pipeline."""
import re
import unicodedata

from lexicon import Lexicon
from textutils import clean_surface, script_profile

MAX_CHARS = 300

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2300-\u23FF\u2B00-\u2BFF\uFE0F\U0001F1E6-\U0001F1FF]")
_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_CURRENCY = re.compile(r"(₹|\brs\.?(?=\s|\d|$)|\binr\b)", re.I)
_DOTTED = re.compile(r"\b([a-z])\.([a-z]{2,})\b")              # b.tech -> btech (no space after the dot, so "e.g. this" is untouched)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d)")                      # 50,000 / 1,25,000 -> 50000 / 125000
_REPEAT = re.compile(r"([A-Za-z\u0900-\u0963])\1{2,}")         # heyyyy -> heyy, क्याााा -> क्याा (letters/matras only, digits untouched)
_NUM = re.compile(r"\b\d+\b")
_PUNCT = re.compile(r"[^\w\u0900-\u0963\u0971-\u097F]+")
_TOKEN = re.compile(r"[\u0900-\u0963\u0971-\u097F]+|[a-z0-9]+")

# hand-made list; the stopword experiment in the preprocessing notebook decides whether it is used
STOPWORDS = set("""ka ki ke hai hain kya mein me ko se par pe tha thi the ho hoga hogi hota hoti aur ya bhi to ye yeh wo woh is us hi
the a an is are of in for and or on at it
का की के है हैं क्या में को से पर पे और या भी तो यह वह था थी थे""".split())

_lex = None


def lexicon():
    global _lex
    if _lex is None:
        _lex = Lexicon()
    return _lex


class InvalidQuery(ValueError):
    """Raised for input that must never reach the model."""


def validate_query(text):
    """Return the cleaned surface string or raise InvalidQuery (empty, whitespace, non-string, no letters, too long)."""
    if text is None or not isinstance(text, str):
        raise InvalidQuery("query must be a string")
    t = clean_surface(text)
    if not t:
        raise InvalidQuery("empty or whitespace-only query")
    if len(t) > MAX_CHARS:
        raise InvalidQuery(f"query longer than {MAX_CHARS} characters")
    script, other = script_profile(t)
    if other:
        raise InvalidQuery("unsupported script (only Devanagari and Latin are handled)")
    if script == "none":
        raise InvalidQuery("no letters in query (emoji/digits/punctuation only)")
    return t


def normalize(text, spell_map=False, lower=True, numbers=True, punct=True, repeats=True, emoji=True, currency=True):
    """Normalisation used before vectorising. Scripts are NOT unified (Devanagari stays Devanagari)."""
    t = unicodedata.normalize("NFC", str(text)).translate(_DEV_DIGITS)
    if emoji:
        t = _EMOJI.sub(" ", t)
    if lower:
        t = t.lower()
    t = _THOUSANDS.sub("", t)
    if currency:
        t = _CURRENCY.sub(" rupee ", t)
    t = _DOTTED.sub(r"\1\2", t)
    if repeats:
        t = _REPEAT.sub(r"\1\1", t)
    if punct:
        t = _PUNCT.sub(" ", t)
    if numbers:
        t = _NUM.sub("num", t)
    t = re.sub(r"\s+", " ", t).strip()
    if spell_map:
        lex = lexicon()
        toks = []
        for w in t.split():
            if w in lex.forms_of and w not in lex.ambiguous:
                w = lex.forms_of[w][0]
            toks.append(w)
        t = " ".join(toks)
    return t


def tokenize(text):
    return _TOKEN.findall(text)


def remove_stopwords(text):
    return " ".join(w for w in tokenize(text) if w not in STOPWORDS)


def prepare_query(text, **kw):
    """Validate then normalise one raw query (used at inference time)."""
    t = normalize(validate_query(text), **kw)
    if not t:
        raise InvalidQuery("nothing left after normalisation")
    return t
