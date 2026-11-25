# Mini Search Engine

A small, dependency-free search engine built from scratch in Python. It indexes
a folder of text documents using an **inverted index** and ranks search results
with **TF-IDF** — the same two ideas every text search system, from a simple
file search tool to early Google, is built on top of.

There's a command-line version and a small Flask web UI, both backed by the
same indexing and ranking code.

```
"python machine learning"  →  ranked list of matching documents, scored and snippeted
```

## Why this project

If you're prepping for intern interviews, this project is small enough to read
end-to-end in one sitting but covers concepts that come up constantly:
inverted indexes, TF-IDF scoring, tokenization, and the basic shape of a
ranking pipeline. It's also intentionally *not* using any search libraries —
every piece of logic is visible and short enough to explain on a whiteboard.

## How it works

### 1. Tokenization (`search_engine/tokenizer.py`)
Raw text gets lowercased, stripped of punctuation, and split into words.
Common words ("the", "is", "and"...) are removed since they appear in almost
every document and don't help distinguish one from another.

### 2. The inverted index (`search_engine/indexer.py`)
A normal ("forward") index would map `document → words`. An **inverted**
index flips that around: `word → documents`. That flip is the entire trick
behind fast text search — instead of scanning every document to check "does
this contain *python*?", you do one dictionary lookup.

```python
index["python"]  →  {"doc1.txt": 3, "doc4.txt": 1}
```

This says "python" appears 3 times in `doc1.txt` and once in `doc4.txt`, and
(implicitly) zero times everywhere else.

### 3. TF-IDF ranking (`search_engine/ranking.py`)
Once you know *which* documents contain a query word, you still need to rank
them. TF-IDF combines two signals:

- **TF (term frequency)** — how often a term shows up in *this* document,
  normalized by the document's length, so a long document doesn't win purely
  by being long.
- **IDF (inverse document frequency)** — how *rare* a term is across the
  whole collection. A word that appears in every document tells you nothing
  useful, so its weight gets pushed toward zero. A rare word that appears in
  only one document is a strong signal, so its weight goes up.

```
score(document, query) = Σ  TF(term, document) × IDF(term)     for each term in query
```

### 4. Snippets (`search_engine/snippet.py`)
A short preview is built around wherever the query term actually appears in
the document — the same idea as the bolded preview text under a Google
result.

## Project structure

```
mini-search-engine/
├── app.py                  # Flask web app
├── cli.py                  # command-line interface
├── requirements.txt
├── data/                   # sample .txt documents to search over
├── search_engine/
│   ├── tokenizer.py        # text → clean list of terms
│   ├── indexer.py          # builds the inverted index
│   ├── ranking.py          # TF-IDF scoring + search()
│   └── snippet.py          # result preview text
├── templates/index.html    # web UI
├── static/style.css
└── tests/test_search_engine.py
```

## Setup

```bash
# clone your copy of the repo, then:
cd mini-search-engine
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**Command line:**
```bash
python cli.py "machine learning"
```

**Web app:**
```bash
python app.py
# then open http://127.0.0.1:5000
```

**Run the tests:**
```bash
pytest
```

Try queries like `python web development`, `ocean climate`, or
`computer history` against the sample documents in `data/`. Drop your own
`.txt` files into that folder to search your own content — no code changes
needed, the index rebuilds from whatever's in the folder.

## Known limitations (worth knowing for an interview)

This project is deliberately small, so it skips things a production system
would need:

- **No stemming/lemmatization** — `"cat"` and `"cats"` are treated as
  completely different terms. A real system would reduce words to a root
  form first.
- **No phrase or boolean queries** — every query is treated as "match any of
  these words," scored by relevance. There's no support for `"exact phrase"`
  or `cat AND dog`.
- **Rebuilds the index from scratch on startup** — fine for a handful of
  files, but a real system indexes incrementally and persists the index to
  disk instead of rebuilding it in memory every time.
- **No spelling correction, synonyms, or query expansion.**

Each of these is a reasonable "what would you add next?" answer if it comes
up — and a reasonable next project once this one feels easy.

## Ideas for extending it

- Swap TF-IDF for **BM25**, a refined version of the same formula most modern
  search systems actually use.
- Add basic **stemming** (e.g. a simple suffix-stripping function) so
  `"running"` and `"run"` match.
- Add **phrase search** using positional indexes (store *where* in the
  document each term appears, not just *how often*).
- Persist the index to a JSON or SQLite file so it doesn't rebuild on every
  restart.
- Add pagination to the web UI for larger result sets.

## License

MIT — see [LICENSE](LICENSE).
