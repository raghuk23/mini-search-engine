"""
Snippet
=======
Builds a short, readable preview of a document, centered on wherever the
query terms actually showed up -- the same idea behind the bolded preview
text under a Google result, just without the bolding.
"""

from .tokenizer import tokenize


def make_snippet(text: str, query: str, window: int = 15, max_chars: int = 220) -> str:
    """
    Return a short excerpt of `text` centered on the first word that
    matches a term from `query`. Falls back to the start of the document
    if nothing matches (which shouldn't happen for documents that scored
    above 0, but keeps this function safe to call on its own).
    """
    words = text.split()
    query_terms = set(tokenize(query))

    center = 0
    for i, word in enumerate(words):
        cleaned = word.strip(".,!?;:\"'()").lower()
        if cleaned in query_terms:
            center = i
            break

    start = max(0, center - window)
    end = min(len(words), center + window)
    snippet = " ".join(words[start:end])

    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0] + "..."

    prefix = "... " if start > 0 else ""
    suffix = " ..." if end < len(words) else ""
    return prefix + snippet + suffix
