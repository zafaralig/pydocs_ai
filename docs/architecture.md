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
- **Data science** — pandas, numpy, scipy, scikit-learn, matplotlib, seaborn, plotly
- **Quant / Finance** — yfinance, statsmodels, ta, cvxpy, pyportfolioopt, quantstats

All docs are downloaded manually by the user and placed in `data/input/<library-name>/`.
Files can be HTML (parsed with BeautifulSoup) or plain text/rst/md (read directly).

---

## Our pipeline

```
Python official docs (downloaded manually by user)
      │
      ▼
  data/input/           ← local folder, gitignored
      │
      ▼
  [ Parser/Chunker ]    ← custom logic
  Read files, extract clean text, split into chunks (~500 tokens)
      │
      ▼
  [ Embedder ]          ← BGE-M3
  Convert each chunk to a vector (list of numbers)
      │
      ▼
  [ Vector DB ]         ← ChromaDB
  Store vectors + original text
      │
      │          ← at query time ─────────────────────────────┐
      ▼                                                        │
  [ Retriever ]                                               │
  Embed the user's question → find closest vectors → return   │
  top-k matching chunks                                       │
      │                                                        │
      ▼                                                        │
  [ LLM ]               ← Ollama (local model)               │
  Prompt = "Answer using these docs: {chunks}\nQuestion: {q}" │
      │                                                        │
      ▼                                                        │
  Streamlit UI  ◄─────────────────────────────────────────────┘
```

---

## Why each tool

### BeautifulSoup
Used to parse the locally downloaded Python HTML documentation files. No internet fetching — we read files from `data/input/` and use BeautifulSoup to extract clean text (strip navigation, headers, footers, keep the actual content).

### BGE-M3
- Developed by BAAI, completely free and open-source
- Runs fully on your machine after the model downloads once (~2GB)
- Produces 1024-dimensional embeddings — richer representation than smaller models
- An *embedding* is just a list of numbers that captures the *meaning* of a sentence — similar meanings produce similar number lists

### ChromaDB
- Zero configuration — just `pip install chromadb` and use it like a dictionary
- Stores both the vector and the original text together
- Handles similarity search internally (cosine similarity by default)

### Ollama
- Runs LLMs locally on your Mac
- Models like `mistral` or `llama3` are free and work well for code help
- No data leaves your machine

---

## Key concepts to understand

| Concept           | Simple explanation                                                |
|-------------------|-------------------------------------------------------------------|
| Vector / Embedding | A list of numbers that represents the "meaning" of a text       |
| Cosine similarity | How similar two vectors are (1.0 = identical meaning, 0 = unrelated) |
| Chunk             | A small piece of a document (~200-500 words) — smaller = more precise retrieval |
| Top-k retrieval   | Return the k most similar chunks to the question                 |
| Context window    | How much text the LLM can see at once — we must fit chunks in it |

---

## Steps we build in order

1. **Scraper** — fetch Python docs HTML, save locally
2. **Parser** — extract clean text, split into chunks, save as JSON
3. **Embedder** — load chunks, generate embeddings, store in ChromaDB
4. **Retriever** — given a query, return top-k relevant chunks
5. **Generator** — pass chunks + query to Ollama, get answer
6. **Chat loop** — simple terminal interface tying it all together
