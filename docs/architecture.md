# RAG Architecture — pydocs_ai

## What is RAG?

RAG stands for **Retrieval-Augmented Generation**. Instead of asking an LLM to answer from memory (which can hallucinate), you:

1. Store real knowledge in a searchable database
2. When a question comes in, *retrieve* the most relevant pieces of that knowledge
3. *Augment* the LLM's prompt with those pieces
4. Let the LLM *generate* an answer grounded in real content

This is why it's called RAG. It's the same idea as giving an open-book exam instead of a closed-book one.

## Knowledge base scope

The chatbot covers documentation for:
- **Python** — official docs (syntax, built-ins, standard library)
- **Data science** — pandas, numpy, matplotlib, seaborn, plotly, statsmodels
- **Quant / Finance** — yfinance, ta, cvxpy, pyportfolioopt, quantstats
- **ML & developer tooling** — PyTorch, sentence-transformers, FlagEmbedding, ChromaDB, Ollama, BeautifulSoup, lxml, tiktoken, openpyxl

All docs are downloaded manually by the user and placed in `data/input/<library-name>/`.
Files can be HTML (parsed with BeautifulSoup) or plain text / RST / MD / ipynb.

---

## Pipeline

```
Docs downloaded manually by user
      │
      ▼
  data/input/           ← local folder, gitignored
      │
      ▼
  [ Parser ]            ← BeautifulSoup + plain text
  Read files, extract clean text
      │
      ▼
  [ Embedder ]          ← BGE-M3
  Chunk text (800 tokens, 100 overlap) → embed each chunk → store in ChromaDB
      │
      ▼
  [ ChromaDB ]          ← vector store on disk
      │
      │          ← at query time ─────────────────────────────┐
      ▼                                                        │
  [ Retriever ]                                               │
  Embed the user's question → find closest vectors → return   │
  top-k matching chunks                                       │
      │                                                        │
      ▼                                                        │
  [ LLM ]               ← Ollama (llama3.2, runs locally)    │
  Prompt = system instruction + retrieved chunks + question   │
      │                                                        │
      ▼                                                        │
  Streamlit UI  ◄─────────────────────────────────────────────┘
```

---

## Why each tool

### BeautifulSoup
Parses locally downloaded HTML docs — strips navigation, headers, footers and extracts clean content. No internet fetching.

### BGE-M3
- Developed by BAAI, completely free and open-source
- Runs fully on your machine after the model downloads once (~2GB)
- Produces 1024-dimensional embeddings — richer representation than smaller models
- An *embedding* is a list of numbers that captures the *meaning* of text — similar meanings produce similar number lists

### ChromaDB
- Zero configuration — just `pip install chromadb` and use it like a dictionary
- Stores both the vector and the original text together
- Handles similarity search internally (cosine similarity)

### Ollama
- Runs LLMs locally on your Mac
- Using `llama3.2` — free, open-source, works well for code and doc questions
- No data leaves your machine

---

## Key concepts

| Concept            | Simple explanation                                                |
|--------------------|-------------------------------------------------------------------|
| Vector / Embedding | A list of numbers that represents the "meaning" of a text        |
| Cosine similarity  | How similar two vectors are (1.0 = identical meaning, 0 = unrelated) |
| Chunk              | A small piece of a document (800 tokens) — smaller = more precise retrieval |
| Top-k retrieval    | Return the k most similar chunks to the question                  |
| Context window     | How much text the LLM can see at once — chunks must fit inside it |

---

## Build steps

| Step | Status | Description                              |
|------|--------|------------------------------------------|
| 1    | Done   | Parser — clean text from HTML/MD/RST/ipynb |
| 2    | Done   | Embedder — chunk + embed into ChromaDB   |
| 3    | Done   | Retriever — top-k chunk lookup           |
| 4    | Done   | Generator — Ollama answer from chunks    |
| 5    | Done   | Streamlit UI — chat interface            |
