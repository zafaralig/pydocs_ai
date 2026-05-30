import os
import sys
import time
import subprocess
import requests
import ollama

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import config


def ensure_ollama_running():
    try:
        requests.get(config.ollama_url, timeout=2)
        return
    except requests.ConnectionError:
        pass

    subprocess.Popen(
        ["ollama", "serve"],
        env={**os.environ, "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for _ in range(20):
        try:
            requests.get(config.ollama_url, timeout=1)
            return
        except requests.ConnectionError:
            time.sleep(0.5)

    raise RuntimeError("Ollama did not start in time.")


def build_prompt(query, chunks):
    context = "\n\n---\n\n".join(
        f"[{c['library']}]\n{c['text']}" for c in chunks
    )
    return (
        "You are a helpful Python and data science library documentation assistant.\n"
        "Answer the question using only the context below. "
        "If the answer is not in the context, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )


def generate(query, chunks):
    ensure_ollama_running()
    prompt = build_prompt(query, chunks)
    response = ollama.chat(
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


if __name__ == "__main__":
    from src.vectordb.retriever import retrieve
    from src.feedback.feedback import save_feedback
    query = input("Enter query: ")
    chunks = retrieve(query)
    answer = generate(query, chunks)
    print(f"\n{answer}\n")

    rating = input("Feedback — g = good, b = bad, enter = skip: ").strip().lower()
    if rating == "g":
        save_feedback(query, answer, 1)
        print("Saved to good responses.")
    elif rating == "b":
        save_feedback(query, answer, 0)
        print("Saved to bad responses.")
