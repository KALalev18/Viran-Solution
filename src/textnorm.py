"""Shared text normalisation for titles (used by events dedup and the matcher)."""
import re
import unicodedata

# national "post-award" / boilerplate prefixes seen in titles
PREFIXES = re.compile(
    r"^(jälki-ilmoitus|ennakkoilmoitus|kansallinen hankinta|konkurranse|kunngjøring|"
    r"avis d'attribution|avis de marché|vergabebekanntmachung|bekanntmachung|"
    r"aankondiging|announcement|notice|corrigendum|oikaisu|rättelse)\s*[:\-–]\s*",
    re.I,
)
YEARS = re.compile(r"\b(19|20)\d{2}\b")
NUMS = re.compile(r"\b\d+\b")
PUNCT = re.compile(r"[^\w\s]", re.U)


def clean_title(title: str | None, source: str | None = None) -> str:
    """Human-readable title: drop TED's 'Country – CPV label – ' prefix and portal boilerplate."""
    if not isinstance(title, str) or not title:
        return ""
    t = unicodedata.normalize("NFKC", title).strip()
    if source == "ted":
        parts = t.split(" – ")
        if len(parts) >= 3:
            t = " – ".join(parts[2:])
    t = PREFIXES.sub("", t)
    return t.strip()


def sim_text(title: str | None, source: str | None = None) -> str:
    """Comparison form: lowercase, no punctuation, no years or bare numbers (so 2023-2026 vs 2026-2029 match)."""
    t = clean_title(title, source).lower()
    t = YEARS.sub(" ", t)
    t = NUMS.sub(" ", t)
    t = PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()
