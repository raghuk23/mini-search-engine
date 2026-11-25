"""
Ranking
=======
Scores and ranks documents against a query using TF-IDF.

TF  (term frequency)     -- how often a term shows up in a document,
                             normalized by that document's length, so
                             long documents don't win purely by being long.

IDF (inverse document    -- how rare a term is across the WHOLE collection.
     frequency)              A term that shows up in every document tells
                             you nothing useful about which one to return,
                             so IDF pushes its weight toward zero. A rare
                             term that shows up in only one document is a
                             strong signal, so IDF pushes its weight up.

The final score for a document, given a query, is just:

    score(doc) = sum over each query term of  TF(term, doc) * IDF(term)

This is the same core idea production search engines started from before
layering on things like BM25 (a refined version of this formula), link
analysis (PageRank), and machine-learned ranking on top.
"""

import math

from .indexer import InvertedIndex
from .tokenizer import tokenize


def idf(index: InvertedIndex, term: str) -> float:
    """Inverse document frequency for a single term."""
    doc_freq = index.document_frequency(term)
    if doc_freq == 0:
        return 0.0
    # +1 smoothing on both sides avoids a divide-by-zero for terms that
    # appear in every document, and keeps the curve well behaved.
    return math.log((index.num_documents + 1) / (doc_freq + 1)) + 1


def tf(index: InvertedIndex, term: str, doc_id: str) -> float:
    """Term frequency for one term in one document, normalized by length."""
    raw_count = index.index.get(term, {}).get(doc_id, 0)
    length = index.doc_lengths.get(doc_id, 1) or 1
    return raw_count / length


def score_document(index: InvertedIndex, query_terms: list[str], doc_id: str) -> float:
    """TF-IDF score for one document against an already-tokenized query."""
    return sum(tf(index, term, doc_id) * idf(index, term) for term in query_terms)


def search(index: InvertedIndex, query: str, top_k: int = 5) -> list[tuple[str, float]]:
    """
    Return up to top_k documents for a query, ranked highest score first.
    Documents that share no terms with the query are excluded entirely
    rather than given a score of 0.
    """
    query_terms = tokenize(query)
    if not query_terms:
        return []

    # Only score documents that contain at least one query term. With a
    # bigger corpus, scoring every document in the collection for every
    # query would be wasteful -- this is exactly the shortcut the inverted
    # index exists to enable.
    candidate_docs: set[str] = set()
    for term in query_terms:
        candidate_docs.update(index.index.get(term, {}).keys())

    scored = [
        (doc_id, score_document(index, query_terms, doc_id))
        for doc_id in candidate_docs
    ]
    scored = [pair for pair in scored if pair[1] > 0]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
