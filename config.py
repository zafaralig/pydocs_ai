import os

project_root = os.path.dirname(os.path.abspath(__file__))

# Paths
input_dir   = os.path.join(project_root, "data", "input")         # raw downloaded docs
parsed_dir  = os.path.join(project_root, "data", "processed", "parsed")    # parser output (JSON)
chroma_dir  = os.path.join(project_root, "data", "processed", "chromadb")  # vector DB on disk

# ChromaDB
collection_name = "docs"   # name of the ChromaDB collection

# Chunking
chunk_size     = 800   # max tokens per chunk fed to the embedding model
chunk_overlap  = 100   # token overlap between consecutive chunks to preserve context
min_chunk_size = 200   # tail chunks smaller than this are merged into the previous chunk
batch_size     = 32    # number of chunks embedded in one model forward pass

# Parser
min_doc_length = 200   # files shorter than this (chars) are skipped as stubs

# Retrieval
top_k = 5   # number of chunks returned per query

# Models
embedding_model = "BAAI/bge-m3"             # BGE-M3 embedding model (runs locally)
llm_model       = "llama3.2"                # Ollama model used for answer generation
ollama_url      = "http://localhost:11434"  # Ollama server address

# Feedback (saved as JSON for later fine-tuning)
good_response_dir = os.path.join(project_root, "feedback", "good")  # thumbs-up question+answer pairs
bad_response_dir  = os.path.join(project_root, "feedback", "bad")   # thumbs-down question+answer pairs
