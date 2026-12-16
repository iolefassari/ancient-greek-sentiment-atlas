"""Cleaning and normalisation of polytonic Greek text taken from web pages.

The texts come from digitised print editions, so they carry two kinds of noise:
editorial notation (brackets, line numbers, the crux) and Latin or Cyrillic
look-alike letters left inside Greek words by OCR. `clean_text` removes the first
and repairs the second, and returns lower-case Greek with punctuation as separate
tokens.

A note on accents. Unicode has two code points for a Greek vowel with an acute
accent: "tonos" in the basic Greek block (ά U+03AC) and "oxia" in the extended block
(ά U+1F71). They look the same on screen and are different strings to a program.
The text is therefore brought to the composed normal form (NFC), which keeps the
tonos code points only: this is the form used by the treebanks that lemmatisers are
trained on.
"""

import re
import unicodedata

# Latin and Cyrillic look-alikes mapped to the Greek letter they stand for.
OCR_NORMALISATION_MAP = {
    "s": "σ", "c": "κ", "f": "φ", "l": "λ", "i": "ι", "p": "π", "q": "θ", "a": "α",
    "b": "β", "e": "ε", "z": "ζ", "h": "η", "t": "τ", "y": "υ", "u": "υ", "w": "ω",
    "x": "χ", "o": "ο", "r": "ρ", "k": "κ", "m": "μ", "n": "ν", "d": "δ", "g": "γ",
    "j": "ι", "á": "ά", "é": "έ", "í": "ί", "ó": "ό", "ú": "ύ", "ý": "ύ", "ẃ": "ώ",
    "à": "ὰ", "è": "ὲ", "ì": "ὶ", "ò": "ὸ", "ù": "ὺ", "ỳ": "ὺ", "ẁ": "ὼ", "к": "κ",
    "п": "π", "р": "ρ", "ф": "φ", "х": "χ", "а": "α", "е": "ε", "о": "ο", "с": "σ",
    "у": "υ", "н": "η", "в": "β",
}

BRACKETS = r"[\[\]\<\>\{\}\(\)‹›]"
DIGITS_AND_CRITICAL_SIGNS = r"""[\d†…\'"]"""
DASHES = r"[-–—]"
WORD_FINAL_S = r"[sс]\b"  # Latin s or Cyrillic с at the end of a word
PUNCTUATION = r"([.,;·])"
# Greek letters of NFC text: ΐ, ά-ώ (which includes the unaccented alphabet and final
# sigma) and the extended block ἀ-ῼ for breathings, graves, circumflexes and iotas.
NOT_GREEK = r"[^ΐά-ώἀ-ῼ\s\.,;·]"
# The class used in 2025. It starts at α and so leaves out ΐ ά έ ή ί ΰ: those six
# letters were deleted wherever the source page stored them as tonos.
NOT_GREEK_2025 = r"[^α-ώἀ-ῼς\s\.,;·]"
REPEATED_CHARACTER = r"(.)\1{2,}"
WHITESPACE = r"\s+"


def clean_text(text, as_in_2025=False):
    """Return `text` as normalised lower-case polytonic Greek.

    Steps, in order:
    1. lower-case; drop brackets; replace digits, critical signs and dashes by a space;
    2. turn a word-final Latin/Cyrillic s into final sigma, then map every remaining
       Latin or Cyrillic look-alike to its Greek letter;
    3. bring the text to Unicode normal form NFC (see the note at the top);
    4. set punctuation off with spaces, drop everything that is not Greek, a space or
       basic punctuation, collapse runs of three or more identical characters and
       normalise whitespace.

    `as_in_2025=True` skips step 3 and uses the narrower character class of the
    original notebook, to rebuild the corpus of the September 2025 report exactly.
    """
    text = text.lower()
    text = re.sub(BRACKETS, "", text)
    text = re.sub(DIGITS_AND_CRITICAL_SIGNS, " ", text)
    text = re.sub(DASHES, " ", text)

    text = re.sub(WORD_FINAL_S, "ς", text)
    for look_alike, greek in OCR_NORMALISATION_MAP.items():
        text = text.replace(look_alike, greek)

    if not as_in_2025:
        text = unicodedata.normalize("NFC", text)

    text = re.sub(PUNCTUATION, r" \1 ", text)
    text = re.sub(NOT_GREEK_2025 if as_in_2025 else NOT_GREEK, "", text)
    text = re.sub(REPEATED_CHARACTER, r"\1", text)
    return re.sub(WHITESPACE, " ", text).strip()
