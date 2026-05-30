# pydocs_ai

A learning project that builds a RAG-based chatbot to answer questions about Python and data science / quant library docs — fully local, no API keys.

## What it does

1. Reads docs from a local input folder (manually downloaded — no scraping)
2. Parses HTML, Markdown, RST, plain text, and Jupyter notebooks into clean text
3. Chunks and embeds the text using BGE-M3
4. Stores vectors in a local ChromaDB database
5. At query time, embeds the question, retrieves the most relevant chunks
6. Passes chunks to a local LLM via Ollama and returns an answer
7. Streamlit UI for chat interaction

## Tech stack

| Layer       | Tool          | Why                                                     |
|-------------|---------------|---------------------------------------------------------|
| Parser      | BeautifulSoup | Handles HTML docs cleanly, runs locally                 |
| Embeddings  | BGE-M3        | Strong multilingual model, fully local, no API key      |
| Vector DB   | ChromaDB      | Lightweight, local, zero config                         |
| LLM         | Ollama        | Free, open-source, runs on-device                       |
| UI          | Streamlit     | Simple Python-native web UI                             |

## Libraries covered

Python (3.14 standard library) · pandas · numpy · matplotlib · seaborn · plotly · statsmodels · yfinance · quantstats · pyportfolioopt · ta · cvxpy · PyTorch · sentence-transformers · FlagEmbedding · ChromaDB · Ollama · BeautifulSoup · lxml · tiktoken · openpyxl

## Project structure

```
pydocs_ai/
├── config.py               # Central config — paths, model names, chunking params
├── data/                   # Downloaded and processed data (gitignored)
│   ├── input/              # Raw docs, one folder per library
│   └── processed/
│       ├── parsed/         # Parser output (JSON per library)
│       └── chromadb/       # ChromaDB vector store
├── src/
│   ├── parser/             # Parse raw docs into clean text
│   │   └── parser.py
│   ├── embeddings/         # Chunk text and embed into ChromaDB
│   │   └── embedder.py
│   ├── vectordb/           # Retrieve relevant chunks for a query
│   │   ├── retriever.py
│   │   └── retriever.ipynb
│   ├── llm/                # Build prompt and generate answer via Ollama
│   │   ├── llm.py
│   │   └── llm.ipynb
│   └── chatbot/            # Streamlit chat UI
│       └── ask.py
├── docs/                   # Architecture notes
└── requirements.txt
```

## Getting started

```bash
# 1. Clone and set up venv
git clone https://github.com/zafaralig/pydocs_ai.git
cd pydocs_ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Add docs to data/input/<library-name>/

# 3. Parse docs
python src/parser/parser.py

# 4. Embed into ChromaDB
python src/embeddings/embedder.py

# 5. Launch the chat UI
streamlit run src/chatbot/ask.py

# (or query directly from the terminal)
python src/llm/llm.py
```

Ollama must be running (`ollama serve`) with `llama3.2` pulled (`ollama pull llama3.2`).
