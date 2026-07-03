"""
Step 9: RAG query system.

Takes a natural language question about a company, retrieves the most
relevant filing chunks from ChromaDB, and asks Llama to answer using
only those chunks — with citations back to the exact source.

Run with:
    python 09_rag_query.py
"""

import ollama
import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "data/chromadb"
COLLECTION_NAME = "insolvency_filings"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"

# How many chunks to retrieve per query
TOP_K = 8


def retrieve_chunks(query: str, company: str, collection, model) -> list[dict]:
    """
    Retrieve the most relevant chunks for a query,
    filtered to a specific company.
    """
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=TOP_K,
        where={"company": company},
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    return chunks


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Build the prompt we send to the LLM.
    Critical: we explicitly tell it to ONLY use the provided context
    and to cite which chunk each claim comes from.
    """
    context_sections = []
    for i, chunk in enumerate(chunks):
        meta = chunk["metadata"]
        context_sections.append(
            f"[SOURCE {i+1}] Company: {meta['company']} | "
            f"Filing date: {meta['filing_date']} | "
            f"Section: {meta['section']}\n"
            f"{chunk['text']}"
        )

    context = "\n\n---\n\n".join(context_sections)

    prompt = f"""You are a financial analyst reviewing UK company filings.

Answer the question below using ONLY the source excerpts provided.
For every claim you make, cite the source number in square brackets like [SOURCE 1].
If the sources do not contain enough information to answer, say so clearly.
Do NOT use any knowledge outside of the provided sources.

QUESTION: {question}

SOURCES:
{context}

ANSWER:"""

    return prompt


def ask(question: str, company: str, collection, embed_model) -> dict:
    """
    Full RAG pipeline: retrieve → prompt → answer.
    Returns the answer text and the retrieved chunks for citation checking.
    """
    chunks = retrieve_chunks(question, company, collection, embed_model)

    if not chunks:
        return {
            "answer": "No relevant chunks found for this company.",
            "chunks": []
        }

    prompt = build_prompt(question, chunks)

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response["message"]["content"]

    return {
        "answer": answer,
        "chunks": chunks
    }


def print_result(result: dict, question: str, company: str):
    print(f"\n{'=' * 70}")
    print(f"COMPANY: {company}")
    print(f"QUESTION: {question}")
    print(f"{'=' * 70}")
    print(f"\nANSWER:\n{result['answer']}")
    print(f"\n--- RETRIEVED SOURCES ---")
    for i, chunk in enumerate(result["chunks"]):
        meta = chunk["metadata"]
        print(f"\n[SOURCE {i+1}] {meta['filing_date']} | {meta['section']} | distance: {chunk['distance']:.4f}")
        print(f"  {chunk['text'][:200]}...")


if __name__ == "__main__":
    print("Loading embedding model...")
    embed_model = SentenceTransformer(MODEL_NAME)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    print(f"Collection has {collection.count()} chunks\n")

    # Test question on Wilko (insolvent) 
    result = ask(
        question="Does this company show signs of financial distress or going concern issues?",
        company="Wilko",
        collection=collection,
        embed_model=embed_model
    )
    print_result(result, "Does this company show signs of financial distress?", "Wilko")

    print("\n" + "=" * 70)

    # Same question on Greggs (healthy control)
    result = ask(
        question="Does this company show signs of financial distress or going concern issues?",
        company="Greggs",
        collection=collection,
        embed_model=embed_model
    )
    print_result(result, "Does this company show signs of financial distress?", "Greggs")