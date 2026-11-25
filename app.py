"""
Flask web app for the mini search engine.

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os

from flask import Flask, render_template, request

from search_engine.indexer import InvertedIndex
from search_engine.ranking import search
from search_engine.snippet import make_snippet

app = Flask(__name__)

DATA_FOLDER = os.path.join(os.path.dirname(__file__), "data")

# Build the index once at startup rather than on every request. A real
# search engine re-indexes in the background on a schedule (or as
# documents change) and serves queries from this kind of in-memory
# structure -- this is a tiny, single-process version of that same idea.
index = InvertedIndex()
index.build_from_folder(DATA_FOLDER)


@app.route("/", methods=["GET"])
def home():
    query = request.args.get("q", "").strip()
    results = []

    if query:
        raw_results = search(index, query, top_k=10)
        results = [
            {
                "doc_id": doc_id,
                "score": round(score, 4),
                "snippet": make_snippet(index.documents[doc_id], query),
            }
            for doc_id, score in raw_results
        ]

    return render_template(
        "index.html",
        query=query,
        results=results,
        num_docs=index.num_documents,
        searched=bool(query),
    )


if __name__ == "__main__":
    app.run(debug=True)
