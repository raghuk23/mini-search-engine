"""
Indexer
=======
Builds an inverted index from a folder of plain-text documents.

A "forward" index would map doc -> list of words, which is how the
documents are stored on disk. A search engine flips that around: an
INVERTED index maps word -> list of docs (and how often the word shows
up in each). That flip is the whole trick. Instead of scanning every
document to answer "which documents mention python?", you do a single
dictionary lookup.

Example index entry after indexing two documents:
    "python" -> {"doc1.txt": 3, "doc4.txt": 1}

This says "python" appears 3 times in doc1.txt and once in doc4.txt,
and (implicitly) zero times in every other document.
"""

import os
from collections import defaultdict

from .tokenizer import tokenize


class InvertedIndex:
    def __init__(self):
        # term -> {doc_id: term_frequency}
        self.index: dict[str, dict[str, int]] = defaultdict(dict)

        # doc_id -> total number of (non-stopword) tokens in that document.
        # Needed to normalize term frequency -- a word appearing 3 times in
        # a 50-word document is more significant than 3 times in a
        # 5,000-word document.
        self.doc_lengths: dict[str, int] = {}

        # doc_id -> original raw text. Kept around purely so search results
        # can show a snippet of the matching document.
        self.documents: dict[str, str] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        """Tokenize one document and fold its terms into the index."""
        tokens = tokenize(text)
        self.documents[doc_id] = text
        self.doc_lengths[doc_id] = len(tokens)

        for token in tokens:
            self.index[token][doc_id] = self.index[token].get(doc_id, 0) + 1

    def build_from_folder(self, folder_path: str) -> None:
        """Index every .txt file in a folder, one document per file."""
        for filename in sorted(os.listdir(folder_path)):
            if filename.endswith(".txt"):
                path = os.path.join(folder_path, filename)
                with open(path, "r", encoding="utf-8") as f:
                    self.add_document(filename, f.read())

    @property
    def num_documents(self) -> int:
        return len(self.documents)

    def document_frequency(self, term: str) -> int:
        """How many distinct documents contain this term at least once."""
        return len(self.index.get(term, {}))
