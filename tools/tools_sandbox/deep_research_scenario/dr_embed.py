import glob
import os
from datetime import datetime

from argparse import ArgumentParser
from bs4 import BeautifulSoup
from markdownify import markdownify

from dr_utils import *

import pymupdf4llm
pymupdf4llm.use_layout(False)

pdf_to_md_time = 0.0
html_to_md_time = 0.0
embed_time = 0.0
insert_time = 0.0

def pdf_to_markdown(path):
    global pdf_to_md_time
    start_time = datetime.now()
    markdown = pymupdf4llm.to_markdown(path)
    end_time = datetime.now()
    pdf_to_md_time += (end_time - start_time).total_seconds()
    return markdown if isinstance(markdown, str) else str(markdown)


def html_to_markdown(path):
    start_time = datetime.now()

    with open(path, "r", encoding="utf-8", errors="replace") as html_file:
        soup = BeautifulSoup(html_file.read(), "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    
    res = markdownify(str(soup), heading_style="ATX").strip()
    end_time = datetime.now()
    global html_to_md_time
    html_to_md_time += (end_time - start_time).total_seconds()
    
    return res


def file_to_markdown(path):
    print(f"Converting {path} to markdown")
    extension = os.path.splitext(path)[1].lower()
    if extension == ".pdf":
        return pdf_to_markdown(path)
    if extension in {".html", ".htm"}:
        return html_to_markdown(path)
    if extension == ".txt" or extension == ".md":
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            return file.read()
    raise ValueError(f"Unsupported format for markdown conversion: {path}")

def chunk_document(doc: str | list[str], chunk_size: int, overlap: int) -> list[str]:
    """Chunk a document into a list of chunks of a given size with a given overlap.

    Args:
        doc: The document to chunk. Can be a string or a list of strings.
        chunk_size: The size of each chunk in words.
        overlap: The overlap between chunks in words.

    Returns:
        A list of chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of words")
    if overlap < 0:
        raise ValueError("overlap must be a non-negative number of words")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    documents = [doc] if isinstance(doc, str) else doc
    step = chunk_size - overlap
    chunks = []
    for document in documents:
        words = document.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = start + chunk_size
            chunks.append(" ".join(words[start:end]))
            if end >= len(words):
                break
            start += step
    return chunks

def embed_doc(
    client: FaissSqliteClient,
    embedding_fn: BgeOnnxEmbeddingFunction,
    doc_name: str,
    doc_chunks: list[str],
    batch_size: int = 100):

    global embed_time
    global insert_time

    print(f"Embedding {len(doc_chunks)} chunks from {doc_name}")

    # Embed and insert by batch_size number of chunks at a time
    for i in range(0, len(doc_chunks), batch_size):
        batch = doc_chunks[i:i + batch_size]

        start_time = datetime.now()
        embeddings = embedding_fn.encode_documents(batch)
        embed_time += (datetime.now() - start_time).total_seconds()

        start_time = datetime.now()
        data = [{"vector": e, "text": t, "doc_name": doc_name} for e, t in zip(embeddings, batch)]
        client.insert(collection_name="demo_collection", data=data)
        insert_time += (datetime.now() - start_time).total_seconds()

        print(f"Inserted {len(data)} entities from {doc_name}")

def main():
    start_time = datetime.now()
    parser = ArgumentParser()
    parser.add_argument("--chunk_size", type=int, default=200, help="Chunk size in words")
    parser.add_argument("--overlap", type=int, default=50, help="Overlap in words")
    parser.add_argument(
        "--file_path",
        type=str,
        nargs="+",
        action="append",
        required=True,
        help="Glob patterns of input files. Repeat the flag or pass several patterns.",
    )
    args = parser.parse_args()

    embedding_fn = create_embedding_fn()

    client = create_client()

    print("Creating collection if not exists (clearing existing collection)")
    if client.has_collection(collection_name="demo_collection"):
        client.drop_collection(collection_name="demo_collection")
    client.create_collection(
        collection_name="demo_collection",
        dimension=embedding_fn.dim,
        auto_id=True,
    )

    file_paths = [pattern for group in args.file_path for pattern in group]
    matched_files = sorted({
        path
        for pattern in file_paths
        for path in glob.glob(pattern, recursive=True)
        if os.path.isfile(path)
    })
    print("Matched files {}: {}".format(len(matched_files), matched_files))

    for path in matched_files:
        embed_doc(client, embedding_fn, path,
            chunk_document(
                file_to_markdown(path),
                args.chunk_size,
                args.overlap
            )
        )
    end_time = datetime.now()
    print("Parsing and embedding completed in", (end_time - start_time).total_seconds(), "seconds")

    global pdf_to_md_time
    global html_to_md_time
    global embed_time
    global insert_time
    print(f"PDF to MD time: {pdf_to_md_time} seconds")
    print(f"HTML to MD time: {html_to_md_time} seconds")
    print(f"Embed time: {embed_time} seconds")
    print(f"Insert time: {insert_time} seconds")

if __name__ == "__main__":
    main()
