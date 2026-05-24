# RAG Architecture — pydocs_ai

## What is RAG?

RAG stands for **Retrieval-Augmented Generation**. Instead of asking an LLM to answer from memory (which can hallucinate), you:

1. Store real knowledge in a searchable database
2. When a question comes in, *retrieve* the most relevant pieces of that knowledge
3. *Augment* the LLM's prompt with those pieces
4. Let the LLM *generate* an answer grounded in real content

This is why it's called RAG. It's the same idea as giving an open-book exam instead of a closed-book one.

---

## Our pipeline

```
docs.python.org
      │
      ▼
  [ Scraper ]           ← requests + BeautifulSoup
  Fetch HTML pages
      │
      ▼
  [ Parser/Chunker ]    ← custom logic
  Split into text chunks (~500 tokens each)
      │
      ▼
  [ Embedder ]          ← sentence-transformers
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
  Answer to user ◄────────────────────────────────────────────┘
```

---

## Why each tool

### requests + BeautifulSoup
Simple and readable. We're only scraping one well-structured site (docs.python.org), so we don't need Scrapy or Playwright. The HTML is static.

### sentence-transformers
- Runs fully on your machine (no API key or internet needed after install)
- The model `all-MiniLM-L6-v2` is small (~80MB) but produces good embeddings
- An *embedding* is just a list of ~384 numbers that captures the *meaning* of a sentence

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
