"""
Command-line interface for the mini search engine.

Usage:
    python cli.py "your search query"

This builds the index fresh every time you run it. For a handful of demo
documents that's instant; a real system would build the index once and
keep it in memory (or on disk) between queries -- which is exactly what
app.py does for the web version.
"""

import os
import sys

from search_engine.indexer import InvertedIndex
from search_engine.ranking import search
from search_engine.snippet import make_snippet

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python cli.py "your search query"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])

    index = InvertedIndex()
    index.build_from_folder(DATA_FOLDER)

    results = search(index, query, top_k=5)

    if not results:
        print(f'No results found for "{query}".')
        return

    print(f'Top results for "{query}" (out of {index.num_documents} documents):\n')
    for rank, (doc_id, score) in enumerate(results, start=1):
        snippet = make_snippet(index.documents[doc_id], query)
        print(f"{rank}. {doc_id}  (score: {score:.4f})")
        print(f"   {snippet}\n")


if __name__ == "__main__":
    main()
