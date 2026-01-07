
# classic-search-engine

This project is a classic information retrieval search engine built from scratch using TF-IDF and cosine similarity.
It demonstrates the core concepts behind full-text search systems such as ranking, scoring, and top-k retrieval.

## 📌 Description

This project implements a small search engine that allows searching over a corpus of documents.  
It ranks documents based on their relevance to a given query using TF-IDF vectorization and cosine similarity.

- Tokenizes documents and removes stopwords.
- Builds a vocabulary from the corpus.
- Constructs TF-IDF vectors for documents.
- Transforms user queries into TF-IDF vectors.
- Returns the top-k most relevant documents for any query.

---

## ⚙️ Features

- TF-IDF scoring for ranking documents
- Stopwords removal
- Top-k retrieval
- Lightweight and easy to understand
- Educational and demonstrative purpose

---

## Usage example

    Query: "machine learning"
    Top-3 results:

    1. Python is the most popular programming language for data science...
    2. Supervised learning requires precise labels...
    3. Convolutional neural networks are ideal for computer vision...


> **Note:** You can customize the corpus by adding your own documents. Each document should be a dictionary with an `id` and a `text` field, like this:

```python
corpus = [
    {"id": 1, "text": "Your first document here."},
    {"id": 2, "text": "Another document."},
    ...
]