"""
Tokenizer
=========
Turns raw text into a clean list of search terms.

Steps:
1. Lowercase everything, so "Python" and "python" are treated as the same term.
2. Strip punctuation and split on anything that isn't a letter or digit.
3. Drop common "stopwords" (the, is, and, ...) that appear in almost every
   document and carry very little search value on their own.

Keeping this in its own file matters: both the indexer (when building the
index) and the search function (when reading a query) need to tokenize text
the exact same way, or "Python" in a document and "python" in a query would
never match.
"""

import re

# A small, hand-picked list of common English stopwords. Real systems use
# much larger lists (and sometimes language-specific ones), but this is
# enough to noticeably clean up the index for a learning project.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were",
    "in", "on", "at", "to", "of", "for", "with", "as", "by", "this",
    "that", "it", "its", "be", "been", "being", "from", "has", "have",
    "had", "not", "can", "will", "would", "could", "should", "their",
    "they", "which", "than", "into", "out", "about", "also", "such",
    "those", "these", "if", "so", "no", "more", "most", "over", "up",
}

# Matches runs of letters/digits, ignoring everything else (punctuation,
# symbols, etc). This is intentionally simple -- no Unicode handling,
# no contractions logic. It's the kind of thing worth calling out in an
# interview as a known limitation rather than something to over-engineer
# for a demo project.
_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Convert raw text into a list of lowercase, stopword-free tokens."""
    text = text.lower()
    tokens = _WORD_RE.findall(text)
    return [token for token in tokens if token not in STOPWORDS]
