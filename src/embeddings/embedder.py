import os
import json
import hashlib
import time
import torch
import tiktoken
import chromadb
from FlagEmbedding import BGEM3FlagModel

chunk_size = 800
chunk_overlap = 100
min_chunk_size = 200
batch_size = 32
parsed_dir = os.path.join("data", "processed", "parsed")
chroma_dir = os.path.join("data", "processed", "chromadb")
collection_name = "docs"

# cl100k_base approximates token counts well enough for chunking; loaded once since reloading per call is expensive.
tokenizer = tiktoken.get_encoding("cl100k_base")


def chunk_text(text):
    token_ids = tokenizer.encode(text)

    if len(token_ids) <= chunk_size:
        return [text]

    chunks = []
    step = chunk_size - chunk_overlap
    start = 0

    while start < len(token_ids):
        end = min(start + chunk_size, len(token_ids))
        chunk = tokenizer.decode(token_ids[start:end])
        chunks.append(chunk)
        if end == len(token_ids):
            break
        start += step

    # Merge tail into previous chunk if it carries too little information.
    # A tiny tail chunk can score misleadingly high on similarity but gives
    # the LLM almost no context to generate a useful answer from.
    if len(chunks) > 1:
        tail_tokens = len(tokenizer.encode(chunks[-1]))
        if tail_tokens < min_chunk_size:
            merged = chunks[-2] + " " + chunks[-1]
            chunks = chunks[:-2] + [merged]

    return chunks


def make_chunk_id(source, chunk_index):
    # Deterministic ID — same source + index always produces the same ID.
    # This lets us re-run the embedder without creating duplicate entries.
    raw = f"{source}_{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def load_model():
    print("Loading BGE-M3 model...")
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    # use_fp16 halves memory usage with negligible quality loss.
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device=device)
    print("Model loaded.\n")
    return model


def get_collection():
    os.makedirs(chroma_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_dir)
    # get_or_create so re-running the embedder doesn't wipe existing data.
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def embed_and_store(model, collection, chunks, metadatas, ids):
    output = model.encode(
        chunks,
        batch_size=batch_size,
        max_length=chunk_size,
    )
    embeddings = output["dense_vecs"].tolist()

    collection.upsert(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )


def process_library(library_file, model, collection):
    with open(library_file, "r", encoding="utf-8") as f:
        docs = json.load(f)

    library_name = os.path.splitext(os.path.basename(library_file))[0]
    total_chunks = 0

    batch_chunks, batch_metadatas, batch_ids = [], [], []

    for doc in docs:
        chunks = chunk_text(doc["text"])

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = make_chunk_id(doc["source"], chunk_index)

            batch_chunks.append(chunk)
            batch_metadatas.append({
                "source": doc["source"],
                "library": doc["library"],
                "file_type": doc["file_type"],
                "chunk_index": chunk_index,
            })
            batch_ids.append(chunk_id)

            if len(batch_chunks) == batch_size:
                embed_and_store(model, collection, batch_chunks, batch_metadatas, batch_ids)
                total_chunks += len(batch_chunks)
                batch_chunks, batch_metadatas, batch_ids = [], [], []

    # Embed whatever is left in the last partial batch
    if batch_chunks:
        embed_and_store(model, collection, batch_chunks, batch_metadatas, batch_ids)
        total_chunks += len(batch_chunks)

    print(f"  {library_name}: {len(docs)} docs → {total_chunks} chunks")
    return total_chunks


if __name__ == "__main__":
    library_files = sorted([
        os.path.join(parsed_dir, f)
        for f in os.listdir(parsed_dir)
        if f.endswith(".json")
    ])

    print(f"Found {len(library_files)} libraries to embed.")
    print("Note: First run downloads BGE-M3 (~2GB). Subsequent runs use cache.\n")

    model = load_model()
    collection = get_collection()

    start_time = time.time()
    grand_total = 0
    for library_file in library_files:
        grand_total += process_library(library_file, model, collection)

    elapsed = time.time() - start_time
    minutes, seconds = divmod(int(elapsed), 60)
    print(f"\nDone. Total chunks stored in ChromaDB: {grand_total}")
    print(f"Total time: {minutes}m {seconds}s")
