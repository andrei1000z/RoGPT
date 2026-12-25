"""Curățarea textului românesc: diacritice corecte, fără gunoi de meniu, doar română."""
import re
import unicodedata

CEDILLA = str.maketrans({"ş": "ș", "ţ": "ț", "Ş": "Ș", "Ţ": "Ț", "þ": "ț", "Þ": "Ț", "\u00a0": " ", "\u00ad": None, "\u200b": None, "\ufeff": None})
BAD_S = re.compile(r"(?<=[a-zăâîA-Z])º|º(?=[a-zăâî])")
BAD_S_UP = re.compile(r"ª(?=[a-zăâîȘȚA-ZĂÂÎ])|(?<=[A-ZĂÂÎ])ª")
DIACRITICS = re.compile(r"[ăâîșțĂÂÎȘȚ]")
LETTERS = re.compile(r"[^\W\d_]")
WORDS = re.compile(r"[^\W\d_]+")
BOILERPLATE = re.compile(r"(?i)(cookie|toate drepturile|abonează-te|adaugă în coș|trimite unui prieten|autentificare|înregistrare|politica de confidențialitate|click aici|citește mai mult|©)")
STOPWORDS = frozenset("de și în a la cu să pe din care este nu o un mai se că pentru sunt au fost ce ca sau dar prin după al ale lui iar fi".split())
WIKI_TAIL = re.compile(r"\n(Note|Note și referințe|Referințe|Legături externe|Bibliografie|Vezi și|Lectură suplimentară)\s*\n")


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\r", "")
    text = text.translate(CEDILLA)
    text = BAD_S.sub("ș", text)
    text = BAD_S_UP.sub("Ș", text)
    if "ă" not in text and text.count("ã") > 3:
        text = text.replace("ã", "ă").replace("Ã", "Ă")
    return text


def clean_lines(text):
    out, seen, blank = [], set(), False
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            blank = bool(out)
            continue
        if line.count("|") >= 2:
            continue
        if len(line) < 90 and BOILERPLATE.search(line):
            continue
        if len(line) > 25:
            if line in seen:
                continue
            seen.add(line)
        if blank:
            out.append("")
            blank = False
        out.append(line)
    return "\n".join(out)


def is_good_romanian(text, min_chars=200):
    if len(text) < min_chars:
        return False
    sample = text[:4000]
    visible = len(sample) - sample.count(" ") - sample.count("\n")
    letters = len(LETTERS.findall(sample))
    if visible == 0 or letters / visible < 0.72:
        return False
    if len(DIACRITICS.findall(sample)) / max(letters, 1) < 0.025:
        return False
    words = WORDS.findall(sample.lower())
    if len(words) < 30:
        return False
    if sum(w in STOPWORDS for w in words) / len(words) < 0.16:
        return False
    if not 3.0 <= letters / len(words) <= 8.0:
        return False
    if sum(w.isupper() and len(w) > 2 for w in WORDS.findall(sample)) / len(words) > 0.15:
        return False
    punct = sum(sample.count(ch) for ch in ".!?")
    return punct / len(words) > 0.015


def clean_web(text, max_chars=30000):
    text = clean_lines(normalize(text))
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0]
    return text if is_good_romanian(text) else None


def clean_wiki(text):
    text = normalize(text)
    m = WIKI_TAIL.search(text)
    if m:
        text = text[:m.start()]
    text = clean_lines(text)
    return text if len(text) >= 200 and DIACRITICS.search(text) else None
