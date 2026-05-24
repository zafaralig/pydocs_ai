# pydocs_ai

A learning project that builds a RAG-based chatbot to help with Python syntax and small code corrections.

## What it does

1. Fetches Python official documentation from the internet
2. Parses and chunks the docs into meaningful pieces
3. Embeds those chunks into vectors using an open-source model
4. Stores vectors in a local vector database
5. At query time, finds the most relevant doc chunks and passes them to an open-source LLM
6. Returns helpful answers about Python syntax, built-ins, and small code fixes

## Why this project exists

This is a step-by-step learning project for understanding RAG (Retrieval-Augmented Generation) — the technique of grounding an LLM's answers in a specific knowledge base rather than relying only on its training data.

## Tech stack (planned)

| Layer       | Tool                         | Why                                      |
|-------------|------------------------------|------------------------------------------|
| Doc source  | `requests` + `BeautifulSoup` | Simple HTML scraping of docs.python.org  |
| Embeddings  | `sentence-transformers`      | Free, local, no API key needed           |
| Vector DB   | `ChromaDB`                   | Lightweight, runs locally, easy to use   |
| LLM         | Ollama (local)               | Free, open-source, runs on your machine  |
| CLI/UI      | TBD                          | Will decide once core pipeline works     |

## Project structure

```
pydocs_ai/
├── docs/               # Architecture notes and design decisions
├── src/
│   ├── scraper/        # Fetch and parse Python docs
│   ├── embeddings/     # Vectorise text chunks
│   ├── vectordb/       # Store and query embeddings
│   └── chatbot/        # LLM integration and chat loop
├── data/               # Scraped and processed data (gitignored)
├── CLAUDE.md           # Instructions for AI coding assistants
└── requirements.txt    # Python dependencies
```

## Getting started

_Will be filled in as each step is built._

## Learning notes

Each step in the pipeline has a corresponding doc in `docs/` explaining the concept and why we made each design choice.
