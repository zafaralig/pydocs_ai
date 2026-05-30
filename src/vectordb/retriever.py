import os
import torch
import chromadb
from FlagEmbedding import BGEM3FlagModel

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
chroma_dir = os.path.join(project_root, "data", "processed", "chromadb")
collection_name = "docs"

_model = None
_collection = None


def _load():
    global _model, _collection

    if _model is None:
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        _model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device=device)

    if _collection is None:
        client = chromadb.PersistentClient(path=chroma_dir)
        _collection = client.get_collection(name=collection_name)


def retrieve(query, top_k=5):
    _load()

    output = _model.encode([query], batch_size=1)
    query_embedding = output["dense_vecs"][0].tolist()

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "library": meta["library"],
            "distance": dist,
        })

    return chunks


if __name__ == "__main__":
    query = input("Enter query: ")
    results = retrieve(query)

    for i, chunk in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"Library : {chunk['library']}")
        print(f"Source  : {chunk['source']}")
        print(f"Distance: {chunk['distance']:.4f}")
        print(f"Chunk   :\n{chunk['text'][:500]}")
