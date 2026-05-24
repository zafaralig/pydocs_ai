import os
import json
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

# Some .html files in the docs are actually XML (sitemaps, RSS feeds).
# The HTML parser still extracts text correctly from them — suppress the noise.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Only these extensions carry useful text content for embedding.
# Everything else (images, CSS, JS, fonts) is skipped.
SUPPORTED_EXTENSIONS = {".html", ".txt", ".md", ".rst", ".py", ".ipynb"}


def get_library_name(filepath):
    # The folder directly inside data/input/ is the library name.
    # e.g. data/input/pandas/... → "pandas"
    parts = filepath.split(os.sep)
    input_index = parts.index("input")
    return parts[input_index + 1]


def parse_html(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "lxml")

    # Remove nav, sidebar, footer — they repeat on every page and add noise
    for tag in soup(["nav", "footer", "script", "style", "head"]):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)


def parse_plain(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def parse_notebook(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        notebook = json.load(f)

    # A notebook is a list of cells. Each cell has a type and source lines.
    # We keep code and markdown cells — they have the actual learning content.
    chunks = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") in ("markdown", "code"):
            source = "".join(cell.get("source", []))
            if source.strip():
                chunks.append(source)

    return "\n\n".join(chunks)


def parse_file(filepath):
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".html":
        return parse_html(filepath)
    elif ext == ".ipynb":
        return parse_notebook(filepath)
    else:
        return parse_plain(filepath)


def process_single_file(filepath):
    # This function runs in a worker process.
    # It must be a top-level function (not a lambda or nested def)
    # because macOS uses "spawn" to start new processes — only picklable
    # objects can be passed across the process boundary.
    try:
        text = parse_file(filepath)
        if not text.strip():
            return None

        return {
            "text": text,
            "source": filepath,
            "library": get_library_name(filepath),
            "file_type": os.path.splitext(filepath)[1].lower(),
        }
    except Exception as e:
        print(f"  [skip] {filepath}: {e}")
        return None


def collect_filepaths(input_dir):
    filepaths = []
    for root, dirs, files in os.walk(input_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                filepaths.append(os.path.join(root, filename))
    return filepaths


def load_all_docs(input_dir):
    filepaths = collect_filepaths(input_dir)
    print(f"Found {len(filepaths)} files to parse...")

    docs = []
    # ProcessPoolExecutor spreads work across CPU cores.
    # On M4 Air (10 cores) this is much faster than sequential parsing,
    # especially for the 13k HTML files which are CPU-heavy (BeautifulSoup).
    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_file, fp): fp for fp in filepaths}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result:
                docs.append(result)
            if i % 1000 == 0:
                print(f"  Parsed {i}/{len(filepaths)}...")

    return docs


def save_parsed_docs(docs, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Group by library and save one JSON file per library.
    # One file per library (not one giant file) so you can inspect or
    # re-process a single library without loading everything.
    by_library = {}
    for doc in docs:
        by_library.setdefault(doc["library"], []).append(doc)

    for library, library_docs in by_library.items():
        output_path = os.path.join(output_dir, f"{library}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(library_docs, f, ensure_ascii=False, indent=2)
        print(f"  Saved {len(library_docs)} docs → {output_path}")


if __name__ == "__main__":
    input_dir = os.path.join("data", "input")
    output_dir = os.path.join("data", "processed", "parsed")

    print("Scanning files...")
    docs = load_all_docs(input_dir)

    print(f"\nTotal documents loaded: {len(docs)}")

    by_library = Counter(doc["library"] for doc in docs)
    for library, count in sorted(by_library.items()):
        print(f"  {library}: {count} files")

    print(f"\nSaving to {output_dir}...")
    save_parsed_docs(docs, output_dir)
    print("\nDone.")
