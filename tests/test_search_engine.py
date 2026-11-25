"""
Unit tests for the mini search engine.

Run with:
    pytest

These intentionally use a tiny, hand-built corpus (3 short documents)
rather than the demo data/ folder, so the expected scores and matches
are easy to reason about by hand.
"""

from search_engine.indexer import InvertedIndex
from search_engine.ranking import idf, search, tf
from search_engine.snippet import make_snippet
from search_engine.tokenizer import tokenize


def build_sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document("doc1.txt", "the cat sat on the mat")
    index.add_document("doc2.txt", "the dog sat on the rug")
    index.add_document("doc3.txt", "cats and dogs are popular pets")
    return index


def test_tokenize_lowercases_and_strips_stopwords():
    tokens = tokenize("The Cat Sat on the Mat!")
    assert "the" not in tokens
    assert "on" not in tokens
    assert "cat" in tokens
    assert "sat" in tokens
    assert "mat" in tokens


def test_tokenize_handles_punctuation():
    tokens = tokenize("search-engines, ranking: and scoring!")
    assert "search" in tokens
    assert "engines" in tokens
    assert "ranking" in tokens
    assert "scoring" in tokens


def test_index_tracks_term_frequency_per_document():
    index = build_sample_index()
    # "sat" appears once in doc1 and once in doc2, zero times in doc3.
    assert index.index["sat"]["doc1.txt"] == 1
    assert index.index["sat"]["doc2.txt"] == 1
    assert "doc3.txt" not in index.index["sat"]


def test_document_frequency_counts_distinct_documents():
    index = build_sample_index()
    # "cat" appears in doc1 (as "cat") -- doc3 has "cats", a different
    # token, since this project doesn't stem words. That's a known,
    # intentional limitation worth knowing about.
    assert index.document_frequency("cat") == 1
    assert index.document_frequency("sat") == 2


def test_idf_is_zero_for_unknown_terms():
    index = build_sample_index()
    assert idf(index, "spaceship") == 0.0


def test_idf_is_higher_for_rarer_terms():
    index = build_sample_index()
    # "mat" appears in 1 document, "sat" appears in 2 -- the rarer term
    # should score a higher IDF.
    assert idf(index, "mat") > idf(index, "sat")


def test_tf_normalizes_by_document_length():
    index = InvertedIndex()
    index.add_document("short.txt", "python python")
    index.add_document("long.txt", "python is great python is great python is great")
    # "python" appears twice in both documents, but short.txt is shorter,
    # so its normalized term frequency should be higher.
    assert tf(index, "python", "short.txt") > tf(index, "python", "long.txt")


def test_search_ranks_more_relevant_document_first():
    index = build_sample_index()
    results = search(index, "cat mat", top_k=5)
    assert results, "expected at least one result"
    top_doc, _ = results[0]
    assert top_doc == "doc1.txt"


def test_search_excludes_documents_with_no_overlap():
    index = build_sample_index()
    results = search(index, "cat mat", top_k=5)
    doc_ids = [doc_id for doc_id, _ in results]
    assert "doc2.txt" not in doc_ids


def test_search_with_empty_query_returns_no_results():
    index = build_sample_index()
    assert search(index, "", top_k=5) == []
    assert search(index, "the on", top_k=5) == []  # only stopwords


def test_make_snippet_centers_on_a_matching_word():
    text = "this is a long sentence about cats and dogs and other pets entirely"
    snippet = make_snippet(text, "dogs", window=2)
    assert "dogs" in snippet
