from __future__ import annotations

import re
from dataclasses import dataclass

POSITIVE_TERMS = {
    "beat",
    "beats",
    "upgrade",
    "upgraded",
    "growth",
    "profit",
    "record",
    "surge",
    "strong",
    "bullish",
}

NEGATIVE_TERMS = {
    "miss",
    "misses",
    "downgrade",
    "downgraded",
    "loss",
    "probe",
    "weak",
    "drop",
    "lawsuit",
    "bearish",
}


@dataclass(frozen=True)
class LexiconSentimentScorer:
    """Small deterministic NLP scorer for local news-headline demos."""

    positive_terms: frozenset[str] = frozenset(POSITIVE_TERMS)
    negative_terms: frozenset[str] = frozenset(NEGATIVE_TERMS)

    def score(self, text: str) -> float:
        tokens = re.findall(r"[a-zA-Z']+", text.lower())
        if not tokens:
            return 0.0
        positive = sum(token in self.positive_terms for token in tokens)
        negative = sum(token in self.negative_terms for token in tokens)
        raw = (positive - negative) / max(1, positive + negative)
        return max(-1.0, min(1.0, raw))

