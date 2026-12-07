"""
ingest.py - Build the health knowledge base for the RAG chatbot.

What it does:
  1. Reads MedQuAD XML files (only the folders in our chosen scope)
     + any .txt files you put in data/extra/
  2. Splits long answers into chunks
  3. Turns each chunk into a vector with nomic-embed-text (via Ollama)
  4. Stores everything in ChromaDB (saved on disk in chroma_db/)

It uses upsert, so you can re-run it any time to ADD new documents
without duplicating the old ones.
"""

import os
import glob
import xml.etree.ElementTree as ET

import chromadb
import ollama

# ---------------- Configuration ----------------
DATA_DIR = "data/MedQuAD"
EXTRA_DIR = "data/extra"          # put your own .txt files here later
DB_DIR = "chroma_db"
COLLECTION = "health_kb"
EMBED_MODEL = "nomic-embed-text"

# Our scope: chronic & common diseases + prevention
# 1=CancerGov 4=MedlinePlus topics 5=NIDDK 6=NINDS 7=SeniorHealth 8=NHLBI 9=CDC
FOLDER_PREFIXES = ["1_", "4_", "5_", "6_", "7_", "8_", "9_"]

CHUNK_SIZE = 1500      # characters per chunk
CHUNK_OVERLAP = 200    # characters shared between consecutive chunks
BATCH_SIZE = 32        # how many chunks we embed at once


# ---------------- Helpers ----------------
def chunk_text(text):
    """Split a long text into overlapping pieces."""
    text = " ".join(text.split())  # clean whitespace
    if len(text) <= CHUNK_SIZE:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def load_medquad():
    """Yield (id, text, metadata) for every Q&A pair in the chosen folders."""
    folders = [
        f for f in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, f))
        and any(f.startswith(p) for p in FOLDER_PREFIXES)
    ]
    print(f"Folders in scope: {sorted(folders)}")

    for folder in sorted(folders):
        for path in glob.glob(os.path.join(DATA_DIR, folder, "*.xml")):
            try:
                root = ET.parse(path).getroot()
            except ET.ParseError:
                continue

            source = root.get("source", folder)
            url = root.get("url", "") or ""
            focus = (root.findtext("Focus") or "").strip()
            fname = os.path.splitext(os.path.basename(path))[0]

            for qa in root.iter("QAPair"):
                question = (qa.findtext("Question") or "").strip()
                answer = (qa.findtext("Answer") or "").strip()
                if not question or not answer:
                    continue  # skip empty answers

                q_el = qa.find("Question")
                qtype = q_el.get("qtype", "") if q_el is not None else ""
                pid = qa.get("pid", "0")

                for i, chunk in enumerate(chunk_text(answer)):
                    text = f"Topic: {focus}\nQuestion: {question}\nAnswer: {chunk}"
                    doc_id = f"{folder}_{fname}_{pid}_{i}"
                    meta = {
                        "source": source,
                        "focus": focus,
                        "question": question,
                        "qtype": qtype,
                        "url": url,
                    }
                    yield doc_id, text, meta


def load_extra():
    """Yield (id, text, metadata) for .txt files in data/extra/."""
    if not os.path.isdir(EXTRA_DIR):
        return
    for path in glob.glob(os.path.join(EXTRA_DIR, "*.txt")):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8", errors="ignore") as f:
            content = f.read()
        for i, chunk in enumerate(chunk_text(content)):
            meta = {"source": "extra", "focus": name, "question": "", "qtype": "", "url": ""}
            yield f"extra_{name}_{i}", f"Topic: {name}\n{chunk}", meta


def embed(texts):
    """Get embedding vectors from Ollama (nomic needs the 'search_document:' prefix)."""
    resp = ollama.embed(model=EMBED_MODEL, input=[f"search_document: {t}" for t in texts])
    return resp["embeddings"]


# ---------------- Main ----------------
def main():
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    docs = list(load_medquad()) + list(load_extra())
    print(f"Chunks to index: {len(docs)}")

    for start in range(0, len(docs), BATCH_SIZE):
        batch = docs[start:start + BATCH_SIZE]
        ids = [d[0] for d in batch]
        texts = [d[1] for d in batch]
        metas = [d[2] for d in batch]
        collection.upsert(ids=ids, documents=texts, metadatas=metas, embeddings=embed(texts))
        done = min(start + BATCH_SIZE, len(docs))
        print(f"\rIndexed {done}/{len(docs)}", end="", flush=True)

    print(f"\nDone. Collection '{COLLECTION}' now has {collection.count()} chunks.")

    # Quick sanity test
    test_q = "How can I prevent high blood pressure?"
    q_emb = ollama.embed(model=EMBED_MODEL, input=[f"search_query: {test_q}"])["embeddings"]
    res = collection.query(query_embeddings=q_emb, n_results=3)
    print(f"\nTest query: {test_q}")
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        print(f"  - {meta['focus']} | {meta['question']} (distance {dist:.3f})")


if __name__ == "__main__":
    main()
