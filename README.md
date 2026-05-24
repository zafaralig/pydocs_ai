# pydocs_ai

A learning project that builds a RAG-based chatbot to help with Python syntax and small code corrections.

## What it does

1. Reads Python official documentation from a local input folder (manually downloaded, not scraped)
2. Parses and chunks the docs into meaningful pieces
3. Embeds those chunks into vectors using BGE-M3
4. Stores vectors in a local ChromaDB database
5. At query time, finds the most relevant doc chunks and passes them to a local LLM via Ollama
6. Returns helpful answers about Python syntax, built-ins, and small code fixes via a Streamlit UI

## Why this project exists

This is a step-by-step learning project for understanding RAG (Retrieval-Augmented Generation) — the technique of grounding an LLM's answers in a specific knowledge base rather than relying only on its training data.

## Tech stack (planned)

| Layer       | Tool              | Why                                                           |
|-------------|-------------------|---------------------------------------------------------------|
| Doc source  | Local folder      | Python official docs downloaded manually into `data/input/`   |
| HTML parser | BeautifulSoup     | Parse downloaded HTML files, extract clean text               |
| Embeddings  | BGE-M3            | Strong multilingual model, runs locally, no API key           |
| Vector DB   | ChromaDB          | Lightweight, runs locally, easy to use                        |
| LLM         | Ollama            | Free, open-source, runs on your machine                       |
| UI          | Streamlit         | Simple Python-native web UI, easy to iterate on               |

## Project structure

```
pydocs_ai/
├── docs/               # Architecture notes and design decisions
├── src/
│   ├── parser/         # Parse downloaded docs (HTML, txt, md, ipynb, etc.)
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
