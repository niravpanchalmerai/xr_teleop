"""Product knowledge for Gemini Live: Meril's brochures (PDF) and USP sheet (xlsx), searchable.

Build the index once (and again when documents change; unchanged files are cached):
    env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/knowledge.py build ~/Documents/Meril_Products
Try a search:
    env -u PYTHONPATH .venv-tahiti/bin/python teleop/tahiti/knowledge.py search "Myval sizes"

How the index is made:
  - PDFs with real text: pdftotext (poppler-utils). Brochures whose text is only in pictures
    (about half): each page rendered to JPEG and read by Gemini (EXTRACT_MODEL), word for word.
  - The xlsx: one entry per product row (name, USPs, sizes).
  - Identical files (the Hip and Knee folders share several) are indexed once.
  - Text in chunks of about CHUNK_CHARS, each labelled with its category and document, embedded
    with EMBED_MODEL. One catalog line per document (what it covers) goes into Gemini's prompt,
    so it knows what exists and when to look things up.

At run time voice_chat.py gives Gemini Live a lookup_products(query) tool; search() answers it
from this index: keyword (BM25) and meaning (embeddings) rankings merged, so exact product names
and codes match even if the embedding call is slow or fails. Nothing leaves the laptop at search
time except the query's embedding request.

Index files, in INDEX_DIR (default ~/.cache/xr_teleoperate/knowledge): chunks.jsonl,
embeddings.npy, catalog.txt, meta.json, and cache/ (extracted text per file hash).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = Path(os.environ.get("XR_KNOWLEDGE_DIR", Path.home() / ".cache" / "xr_teleoperate" / "knowledge"))
EXTRACT_MODELS = os.environ.get("XR_KNOWLEDGE_EXTRACT_MODEL", "gemini-3.8-flash,gemini-3.5-flash").split(",")
EXTRACT_MODEL = EXTRACT_MODELS[0]
EMBED_MODEL = os.environ.get("XR_KNOWLEDGE_EMBED_MODEL", "gemini-embedding-2")
EMBED_DIMS = 768
CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200
MIN_TEXT_PER_PAGE = 300       # fewer pdftotext characters a page than this: the text is in pictures
PAGES_PER_REQUEST = 8         # rendered pages per Gemini extraction request
RENDER_DPI = 110
WORKERS = 4
RESULTS = 5                   # chunks returned per lookup
RESULT_MAX_CHARS = 7000       # what Gemini gets back per lookup, at most
EMBED_TIMEOUT_S = 2.5         # at search time: slower than this, keywords alone answer

EXTRACT_PROMPT = (
    "These are pages of a Meril medical product brochure. Transcribe ALL of the information on them "
    "as clean Markdown: product names, descriptions, features and benefits, indications, "
    "specifications, sizes, ordering or catalogue codes, and every table (as a Markdown table). "
    "Keep the original wording and numbers exactly. Do not add, explain or summarise anything that is "
    "not printed on the pages. Leave out page decorations, page numbers and repeated footers."
)
# For pages the transcription is refused on (finish reason RECITATION: the brochure is on the web,
# and Gemini will not repeat published text word for word): the same facts, reworded.
FACTS_PROMPT = (
    "This is a page of a Meril medical product brochure. List every fact on it as concise Markdown "
    "bullet points in your own words: product names, what each product is, features, indications, "
    "specifications, sizes, throughput and other numbers, codes, and table contents. Keep every "
    "number, unit, size and code exactly as printed. Add nothing that is not on the page."
)
CATALOG_PROMPT = (
    "Below is the text of one Meril product document. Reply with ONE line, at most 30 words: the "
    "product name(s) it covers and what they are, e.g. 'Myval THV: balloon-expandable transcatheter "
    "aortic heart valve, sizes 20-32 mm'. No preamble.\n\n"
)


# =================================================================================
# Build
# =================================================================================

def _client():
    sys.path.insert(0, str(REPO_ROOT))
    from teleop.tahiti.voice_chat import gemini_client   # loads .env (GEMINI_API_KEY)

    return gemini_client()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pdf_pages(path: Path) -> int:
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"^Pages:\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else 1


def _pdftotext(path: Path) -> str:
    return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True).stdout


def _generate(client, contents, what: str, attempts: int = 6) -> str:
    """generate_content on the first extraction model that answers; busy (503) or failing ones
    are retried, then the next model is tried."""
    last = None
    for attempt in range(attempts):
        model = EXTRACT_MODELS[attempt % len(EXTRACT_MODELS)]
        try:
            text = client.models.generate_content(model=model, contents=contents).text or ""
            if not text.strip():                    # seen from a busy model: an answer with no text
                raise RuntimeError("empty answer")
            return text
        except Exception as e:
            last = e
            print(f"  {what}: {model}: {str(e)[:90]}; retrying", file=sys.stderr, flush=True)
            time.sleep(3 * (attempt + 1))
    raise last


def _gemini_read_pdf(client, path: Path, pages: int) -> str:
    """Render the pages and have Gemini transcribe them, PAGES_PER_REQUEST at a time."""
    from google.genai import types

    parts_out = []
    with tempfile.TemporaryDirectory(prefix="kb_pages_") as tmp:
        subprocess.run(["pdftoppm", "-r", str(RENDER_DPI), "-jpeg", "-jpegopt", "quality=80", str(path),
                        f"{tmp}/p"], check=True, capture_output=True)
        images = sorted(Path(tmp).glob("p*.jpg"))
        for start in range(0, len(images), PAGES_PER_REQUEST):
            batch = images[start:start + PAGES_PER_REQUEST]
            contents = [types.Part.from_bytes(data=img.read_bytes(), mime_type="image/jpeg") for img in batch]
            contents.append(EXTRACT_PROMPT)
            what = f"{path.name} pages {start + 1}-{start + len(batch)}"
            try:
                parts_out.append(_generate(client, contents, what, attempts=2 if len(batch) > 1 else 6))
            except Exception:
                if len(batch) == 1:
                    raise
                # Big, dense pages together can leave the model no room to answer: one at a time.
                print(f"  {what}: reading page by page", file=sys.stderr, flush=True)
                for n, part in enumerate(contents[:-1]):
                    page = f"{path.name} page {start + n + 1}"
                    try:
                        parts_out.append(_generate(client, [part, EXTRACT_PROMPT], page, attempts=2))
                    except Exception:
                        print(f"  {page}: transcription refused, taking its facts instead", file=sys.stderr, flush=True)
                        parts_out.append(_generate(client, [part, FACTS_PROMPT], page))
    return "\n\n".join(parts_out)


def _catalog_line(client, title: str, text: str) -> str:
    try:
        line = " ".join(_generate(client, CATALOG_PROMPT + text[:8000], f"catalog {title}").split())
    except Exception as e:
        print(f"  catalog line for {title}: {str(e)[:100]}", file=sys.stderr)
        line = ""
    return line or title


def _extract(client, path: Path, src: Path, cache: Path) -> dict:
    """Text and catalog line of one PDF, cached by file hash."""
    digest = _sha(path)
    cached = cache / f"{digest}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    pages = _pdf_pages(path)
    text = _pdftotext(path)
    how = "pdftotext"
    if len(text.strip()) < MIN_TEXT_PER_PAGE * pages:
        text, how = _gemini_read_pdf(client, path, pages), "gemini"
    rel = path.relative_to(src)
    record = {"sha": digest, "path": str(rel), "pages": pages, "how": how, "text": text,
              "catalog": _catalog_line(client, rel.stem, text)}
    cached.write_text(json.dumps(record, ensure_ascii=False))
    return record


def _xlsx_rows(path: Path, src: Path) -> list[dict]:
    """One record per product row of the USP sheet: name, USPs, sizes, under its category."""
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    records = []
    for ws in wb.worksheets:
        category = ws.title.replace("-Done", "").strip()
        header, group = None, ""
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() if c is not None else "" for c in row]
            cells = ["" if c in ("#VALUE!", "None") else c for c in cells]
            if not any(cells):
                continue
            if header is None and any(c.lower() == "product name" for c in cells):
                header = [c.lower() for c in cells]
                continue
            filled = [c for c in cells if c]
            if len(filled) == 1 and len(filled[0]) < 80:         # a group heading
                group = filled[0]
                continue
            fields = {}
            for i, c in enumerate(cells):
                if not c or c.replace(".", "").isdigit() and len(c) < 5:   # skip "Sr No." numbers
                    continue
                name = header[i] if header and i < len(header) and header[i] else f"col{i}"
                if "image" in name:
                    continue
                fields[name] = c
            if not fields:
                continue
            product = fields.pop("product name", "") or next(iter(fields.values()))[:60]
            lines = [f"Product: {product}"] + [f"{k.title()}: {v}" for k, v in fields.items() if v != product]
            records.append({"title": f"{category} / {group} / {product}".replace(" /  /", " /"),
                            "text": "\n".join(lines), "source": f"{path.relative_to(src)} ({ws.title})"})
    return records


def _chunks(title: str, source: str, text: str) -> list[dict]:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        if end < len(text):                         # end at a paragraph or sentence if one is near
            cut = max(text.rfind("\n\n", start + CHUNK_CHARS // 2, end), text.rfind(". ", start + CHUNK_CHARS // 2, end))
            if cut > start:
                end = cut + 1
        out.append({"title": title, "source": source, "text": f"[{title}]\n{text[start:end].strip()}"})
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return out


def _embed(client, texts: list[str], task: str) -> "list[list[float]]":
    from google.genai import types

    out = []
    for i in range(0, len(texts), 64):
        batch = texts[i:i + 64]
        for attempt in range(4):
            try:
                # One Content per text: gemini-embedding-2 takes a plain list of strings as the parts
                # of ONE input and returns a single embedding for the whole batch.
                reply = client.models.embed_content(
                    model=EMBED_MODEL, contents=[types.Content(parts=[types.Part(text=t)]) for t in batch],
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIMS))
                if len(reply.embeddings) != len(batch):
                    raise RuntimeError(f"{len(reply.embeddings)} embeddings for {len(batch)} texts")
                out += [e.values for e in reply.embeddings]
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  embedding retry: {str(e)[:100]}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
    return out


def build(src: Path, out: Path = INDEX_DIR) -> None:
    import numpy as np

    src = src.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    client = _client()

    pdfs, seen = [], {}
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() == ".pdf" and path.is_file():
            digest = _sha(path)
            if digest in seen:
                print(f"same file as {seen[digest].relative_to(src)}: {path.relative_to(src)}")
                continue
            seen[digest] = path
            pdfs.append(path)
    print(f"{len(pdfs)} PDFs to index (cached ones are reused)", flush=True)

    records = []
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(_extract, client, p, src, cache): p for p in pdfs}
        for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            p = jobs[job]
            try:
                r = job.result()
                records.append(r)
                print(f"[{n}/{len(pdfs)}] {r['how']:9s} {len(r['text']):6d} chars  {p.relative_to(src)}", flush=True)
            except Exception as e:
                print(f"[{n}/{len(pdfs)}] FAILED {p.relative_to(src)}: {str(e)[:150]}", flush=True)

    chunks, catalog = [], []
    for r in sorted(records, key=lambda r: r["path"]):
        rel = Path(r["path"])
        title = f"{rel.parts[0] if len(rel.parts) > 1 else 'General'} / {rel.stem}"
        catalog.append(f"- {rel.parts[0] if len(rel.parts) > 1 else 'General'}: {r['catalog']}")
        chunks += _chunks(title, r["path"], r["text"])
    for xlsx in sorted(src.rglob("*.xlsx")):
        rows = _xlsx_rows(xlsx, src)
        print(f"{len(rows)} product rows from {xlsx.relative_to(src)}")
        for row in rows:
            chunks += _chunks(row["title"], row["source"], row["text"])
    print(f"{len(chunks)} chunks; embedding with {EMBED_MODEL} ...", flush=True)

    vectors = np.asarray(_embed(client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT"), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    np.save(out / "embeddings.npy", vectors)
    with open(out / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "catalog.txt").write_text("\n".join(catalog) + "\n")
    (out / "meta.json").write_text(json.dumps({
        "source": str(src), "built": time.strftime("%Y-%m-%d %H:%M:%S"), "documents": len(records),
        "chunks": len(chunks), "embed_model": EMBED_MODEL, "dims": EMBED_DIMS, "extract_models": EXTRACT_MODELS,
    }, indent=1))
    print(f"index written to {out}: {len(records)} documents, {len(chunks)} chunks, "
          f"{sum(r['how'] == 'gemini' for r in records)} read by Gemini")


# =================================================================================
# Search (run time, in the voice chat process)
# =================================================================================

_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Knowledge:
    """The built index. search() is thread-safe; it never raises (it returns a short note)."""

    def __init__(self, directory: Path = INDEX_DIR) -> None:
        import numpy as np

        self.dir = Path(directory)
        self.chunks = [json.loads(line) for line in open(self.dir / "chunks.jsonl")]
        self.vectors = np.load(self.dir / "embeddings.npy")
        self.catalog = (self.dir / "catalog.txt").read_text().strip()
        self.meta = json.loads((self.dir / "meta.json").read_text())
        # BM25 over the same chunks
        self.docs = [Counter(_tokens(c["text"])) for c in self.chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - k + 0.5) / (k + 0.5)) for t, k in df.items()}
        self._client = None

    def _bm25(self, query: str) -> list[int]:
        terms = [t for t in _tokens(query) if t in self.idf]
        k1, b = 1.5, 0.75
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in terms:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.lengths[i] / self.avg_len))
            if s > 0:
                scores.append((s, i))
        return [i for _, i in sorted(scores, reverse=True)[:30]]

    def _semantic(self, query: str) -> list[int]:
        import numpy as np

        if self._client is None:
            self._client = _client()
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            job = pool.submit(_embed, self._client, [query], "RETRIEVAL_QUERY")
            q = np.asarray(job.result(timeout=EMBED_TIMEOUT_S)[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        sims = self.vectors @ q
        return [int(i) for i in np.argsort(-sims)[:30]]

    def search(self, query: str, k: int = RESULTS) -> str:
        """The best k chunks for the query, as text for Gemini (with where each comes from)."""
        query = (query or "").strip()
        if not query:
            return "No query given."
        rankings = [self._bm25(query)]
        try:
            rankings.append(self._semantic(query))
        except Exception as e:
            print(f"[knowledge] embedding failed, keywords only: {str(e)[:100]}", file=sys.stderr, flush=True)
        fused = Counter()
        for ranking in rankings:                    # reciprocal rank fusion
            for rank, i in enumerate(ranking):
                fused[i] += 1.0 / (60 + rank)
        best = [i for i, _ in fused.most_common(k)]
        if not best:
            return "Nothing about that in Meril's product documents."
        out, size = [], 0
        for i in best:
            text = self.chunks[i]["text"]
            if size + len(text) > RESULT_MAX_CHARS:
                break
            out.append(f"(source: {self.chunks[i]['source']})\n{text}")
            size += len(text)
        return "\n\n---\n\n".join(out)


def load(directory: Path | None = INDEX_DIR) -> Knowledge | None:
    """The index if it has been built, else None."""
    if directory is None or not (Path(directory) / "chunks.jsonl").exists():
        return None
    return Knowledge(directory)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Meril product knowledge for Gemini Live")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="index a folder of PDFs and xlsx files")
    b.add_argument("source", type=Path)
    b.add_argument("--out", type=Path, default=INDEX_DIR)
    s = sub.add_parser("search", help="try a lookup, as Gemini would")
    s.add_argument("query")
    s.add_argument("--index", type=Path, default=INDEX_DIR)
    args = p.parse_args(argv)
    if args.cmd == "build":
        build(args.source, args.out)
    else:
        kb = load(args.index)
        if kb is None:
            sys.exit(f"no index in {args.index}: run the build first")
        t0 = time.monotonic()
        result = kb.search(args.query)
        print(result)
        print(f"\n({time.monotonic() - t0:.2f} s, {len(result)} chars)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
