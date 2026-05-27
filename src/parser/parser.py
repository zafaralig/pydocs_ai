import os
import re
import json
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

supported_extensions = {".html", ".txt", ".md", ".rst", ".py", ".ipynb"}

# Filenames that are never useful doc content regardless of library.
skip_filenames = {"robots.txt", "conf.py", "setup.py", "setupinfo.py"}

# Minimum doc length — filters out stub files (RST stubs, empty pages, etc.)
min_doc_length = 200

# Block-level elements that should produce a newline break in extracted text.
# Using separator="" in get_text + explicit newlines after block elements lets
# inline tokens (spans, code) concatenate naturally without token-per-line fragmentation.
block_tags = {
    "p", "div", "section", "article",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "li", "dt", "dd", "blockquote", "pre",
    "tr", "th", "td", "hr",
}


def get_library_name(filepath):
    # The folder directly inside data/input/ is the library name.
    # e.g. data/input/pandas/... → "pandas"
    parts = filepath.split(os.sep)
    input_index = parts.index("input")
    return parts[input_index + 1]


def parse_html(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "lxml")

    for tag in soup(["nav", "footer", "script", "style", "head"]):
        tag.decompose()

    # lxml's docs embed a full-site nav in <div id="sidemenu"> and a donation
    # banner in <div class="banner"> before the actual content.
    for tag in soup.find_all(id="sidemenu"):
        tag.decompose()
    for tag in soup.find_all(class_="banner"):
        tag.decompose()

    # Target the main content area to cut navigation noise.
    # Most doc sites wrap content in <main> or role="main".
    # Fall back to <body> if neither exists.
    main = (
        soup.find("main") or
        soup.find(attrs={"role": "main"}) or
        soup.find("article") or
        soup.body or
        soup
    )

    # Some sites (e.g. PyTorch) wrap rating widgets and secondary sidebars
    # inside <main> alongside the actual <article>. Narrow down to the article
    # when one exists to exclude that surrounding chrome.
    if main.name != "article":
        inner_article = main.find("article")
        if inner_article:
            main = inner_article

    # Replace <br> with explicit newline so they survive get_text.
    for br in main.find_all("br"):
        br.replace_with("\n")

    # Insert a newline after each block element. Combined with separator=""
    # this preserves paragraph/section breaks while letting inline tokens
    # (spans, code) concatenate without each getting its own line.
    for tag in main.find_all(block_tags):
        tag.insert_after("\n")

    text = main.get_text(separator="")

    # Collapse excess whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def parse_plain(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Some doc sites (ChromaDB, Ollama) prepend an llms.txt navigation hint
    # to every .md file. Strip it — it's meta-content, not documentation.
    if filepath.endswith(".md"):
        text = re.sub(r'^> ## Documentation Index\n(?:>[^\n]*\n)+\n*', '', text)

    return text


def parse_notebook(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        notebook = json.load(f)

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
    # Top-level for macOS spawn multiprocessing (must be picklable).
    try:
        text = parse_file(filepath)

        if len(text.strip()) < min_doc_length:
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

        path_parts = root.split(os.sep)

        # Skip Sphinx source-view pages — rendered Python source, not API docs.
        if "_modules" in path_parts:
            continue

        # Skip Sphinx static asset directories (CSS, JS, images — not content).
        if "_static" in path_parts:
            continue

        # Skip numpy's interactive examples build output (JS bundle artifacts).
        if "lite" in path_parts and "build" in path_parts:
            continue

        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext not in supported_extensions:
                continue

            if filename in skip_filenames:
                continue

            # Skip JS bundle license notices (bootstrap.js.LICENSE.txt etc.)
            if filename.endswith(".LICENSE.txt"):
                continue

            filepaths.append(os.path.join(root, filename))
    return filepaths


def load_all_docs(input_dir):
    filepaths = collect_filepaths(input_dir)
    print(f"Found {len(filepaths)} files to parse...")

    docs = []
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
