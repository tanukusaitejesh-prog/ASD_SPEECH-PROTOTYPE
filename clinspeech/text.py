"""Text normalisation, references and clinical-term recall."""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from whisper_normalizer.english import EnglishTextNormalizer
from wordfreq import zipf_frequency

from .data import Consultation

_norm = EnglishTextNormalizer()

# A word is a "clinical term" if the clinician wrote it in the note, someone said it
# in the consultation, and it is rare in general English (Zipf < 4.0, i.e. fewer than
# ~10 occurrences per million words). Fixed in PREREG.md before any model was run.
TERM_MAX_ZIPF = 4.0
TERM_MIN_LEN = 4


def strip_tags(text: str) -> str:
    text = re.sub(r"</?UNSURE>", "", text)
    text = re.sub(r"<UNIN/>|<INAUDIBLE_SPEECH/>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", _norm(strip_tags(text))).strip()


def reference(c: Consultation, channel: str) -> str:
    return normalize(" ".join(u.text for u in c.utterances[channel]))


@lru_cache(maxsize=None)
def _zipf(word: str) -> float:
    return zipf_frequency(word, "en")


def clinical_terms(c: Consultation) -> set[str]:
    note_words = set(normalize(c.note).split())
    spoken = set((reference(c, "doctor") + " " + reference(c, "patient")).split())
    return {
        w
        for w in note_words & spoken
        if len(w) >= TERM_MIN_LEN and w.isalpha() and _zipf(w) < TERM_MAX_ZIPF
    }


def term_counts(ref: str, hyp: str, terms: set[str]) -> tuple[int, int]:
    """Occurrence-level recall pieces: (hits, reference occurrences)."""
    r, h = Counter(ref.split()), Counter(hyp.split())
    total = sum(r[t] for t in terms)
    hits = sum(min(r[t], h[t]) for t in terms)
    return hits, total
