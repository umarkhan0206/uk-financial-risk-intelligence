"""
Step 8: Embed chunks and store in ChromaDB.

Takes every chunk from data/chunks/ and converts it into a vector
embedding using a local sentence-transformer model. Stores everything
in a persistent ChromaDB database so we can search by meaning later.

Run with:
    python 08_embed_chunks.py
"""

import os
import json
from sentence_transformers import SentenceTransformer
import chromadb

CHUNKS_DIR = os.path.join("data", "chunks")
DB_DIR = os.path.join("data", "chromadb")

# Small, fast, free model — good for financial document retrieval
MODEL_NAME = "all-MiniLM-L6-v2"

# ChromaDB collection name
COLLECTION_NAME = "insolvency_filings"


def load_all_chunks() -> list[dict]:
    """Load every chunk JSON file from data/chunks/"""
    all_chunks = []

    for company_name in sorted(os.listdir(CHUNKS_DIR)):
        company_folder = os.path.join(CHUNKS_DIR, company_name)
        if not os.path.isdir(company_folder):
            continue

        for json_file in sorted(os.listdir(company_folder)):
            if not json_file.endswith("_chunks.json"):
                continue

            json_path = os.path.join(company_folder, json_file)
            with open(json_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)

            # Tag each chunk with its source filename for unique ID generation
            for chunk in chunks:
                chunk["_filename"] = json_file

            all_chunks.extend(chunks)

    return all_chunks


def build_chunk_id(chunk: dict, filename: str) -> str:
    company = chunk["company"].replace(" ", "_")
    idx = chunk["chunk_index"]
    # Use full filename (minus extension) as the unique key
    file_key = filename.replace("_chunks.json", "")
    return f"{company}__{file_key}__{idx}"

def main():
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"Model loaded: {MODEL_NAME}")

    print("\nLoading chunks...")
    chunks = load_all_chunks()
    print(f"Total chunks loaded: {len(chunks)}")

    print("\nConnecting to ChromaDB...")
    client = chromadb.PersistentClient(path=DB_DIR)

    # Delete existing collection if it exists so we start fresh
    try:
        client.delete_collection(COLLECTION_NAME)
        print("Deleted existing collection.")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}  # cosine similarity for text
    )
    print(f"Created collection: {COLLECTION_NAME}")

    # Process in batches to avoid memory issues
    BATCH_SIZE = 100
    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\nEmbedding and storing {len(chunks)} chunks in {total_batches} batches...")

    for batch_num in range(total_batches):
        start = batch_num * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(chunks))
        batch = chunks[start:end]

        # Extract texts and metadata
        texts = [c["text"] for c in batch]
        ids = [build_chunk_id(c, c["_filename"]) for c in batch]
        metadatas = [
            {
                "company": c["company"],
                "filing_date": c["filing_date"],
                "section": c["section"],
                "chunk_index": c["chunk_index"],
                "char_count": c["char_count"],
            }
            for c in batch
        ]

        # Generate embeddings
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        # Store in ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        print(f"  Batch {batch_num + 1}/{total_batches} — chunks {start+1} to {end} stored")

    print(f"\nDone. {collection.count()} chunks stored in ChromaDB at {DB_DIR}")

if __name__ == "__main__":
    # Quick retrieval test
    print("\nTesting retrieval...")
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    model = SentenceTransformer(MODEL_NAME)

    query = "going concern material uncertainty doubt ability to continue"
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )

    print(f"\nTop 5 results for: '{query}'\n")
    for i in range(5):
        meta = results["metadatas"][0][i]
        dist = results["distances"][0][i]
        text_preview = results["documents"][0][i][:200]
        print(f"#{i+1} — {meta['company']} ({meta['filing_date']}) [{meta['section']}]")
        print(f"     Distance: {dist:.4f}")
        print(f"     Preview: {text_preview[:150]}...")
        print()
        
if __name__ == "__main__":
    # Comment out main() and just run the test
    # main()
    
    print("Testing retrieval...")
    # ... rest of test code above