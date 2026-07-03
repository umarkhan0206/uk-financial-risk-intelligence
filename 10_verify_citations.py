"""
Step 10: Citation verification layer.

The LLM sometimes makes claims that aren't supported by the chunks
it cites. This script checks each claim against its cited source
programmatically — catching hallucination without trusting the model.

For each answer:
1. Extract claims and their cited source numbers
2. Check whether the cited chunk actually contains supporting text
3. Flag any claims where the citation doesn't hold up

Run with:
    python 10_verify_citations.py
"""

import re
import ollama
import chromadb
from sentence_transformers import SentenceTransformer

DB_DIR = "data/chromadb"
COLLECTION_NAME = "insolvency_filings"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"
TOP_K = 8


def retrieve_chunks(query: str, company: str, collection, model) -> list[dict]:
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
    chunks = retrieve_chunks(question, company, collection, embed_model)
    if not chunks:
        return {"answer": "No relevant chunks found.", "chunks": []}
    prompt = build_prompt(question, chunks)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return {
        "answer": response["message"]["content"],
        "chunks": chunks
    }


def extract_citations(answer: str) -> list[tuple[str, list[int]]]:
    """
    Extract sentences and their cited source numbers from the answer.
    Returns list of (sentence, [source_numbers]) tuples.
    """
    # Split answer into sentences
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())

    cited = []
    for sentence in sentences:
        # Find all [SOURCE N] references in this sentence
        source_nums = re.findall(r'\[SOURCE (\d+)\]', sentence)
        if source_nums:
            nums = [int(n) for n in source_nums]
            cited.append((sentence, nums))

    return cited


def verify_claim(claim: str, chunk_text: str, embed_model) -> dict:
    """
    Check whether a claim is supported by a chunk using two methods:

    Method 1 - Keyword check: do key words from the claim appear in the chunk?
    Method 2 - Semantic similarity: is the claim semantically close to the chunk?

    Returns a verdict with both scores.
    """
    # Method 1: keyword overlap
    # Extract meaningful words from claim (ignore stopwords)
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "has", "have",
        "had", "this", "that", "these", "those", "in", "on", "at", "to",
        "for", "of", "and", "or", "but", "with", "by", "from", "as",
        "it", "its", "their", "they", "we", "our", "be", "been", "being",
        "not", "no", "also", "which", "that", "there", "been", "will",
        "would", "could", "should", "may", "might", "source", "notes"
    }

    claim_words = set(re.findall(r'\b[a-z]{4,}\b', claim.lower()))
    claim_words -= stopwords
    chunk_lower = chunk_text.lower()

    if claim_words:
        matches = sum(1 for w in claim_words if w in chunk_lower)
        keyword_score = matches / len(claim_words)
    else:
        keyword_score = 0.0

    # Method 2: semantic similarity
    claim_clean = re.sub(r'\[SOURCE \d+\]', '', claim).strip()
    embeddings = embed_model.encode([claim_clean, chunk_text])
    # Cosine similarity
    import numpy as np
    cos_sim = float(
        np.dot(embeddings[0], embeddings[1]) /
        (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
    )

    # Verdict
    supported = keyword_score >= 0.3 or cos_sim >= 0.5

    return {
        "keyword_score": round(keyword_score, 3),
        "semantic_similarity": round(cos_sim, 3),
        "supported": supported
    }


def verify_answer(answer: str, chunks: list[dict], embed_model) -> dict:
    """
    Verify all cited claims in an answer against their source chunks.
    Returns a verification report.
    """
    cited_sentences = extract_citations(answer)

    if not cited_sentences:
        return {
            "total_cited_claims": 0,
            "supported": 0,
            "unsupported": 0,
            "hallucination_rate": None,
            "details": [],
            "note": "No cited claims found in answer"
        }

    results = []
    supported_count = 0
    unsupported_count = 0

    for sentence, source_nums in cited_sentences:
        for source_num in source_nums:
            # Source numbers are 1-indexed
            chunk_idx = source_num - 1
            if chunk_idx >= len(chunks):
                results.append({
                    "claim": sentence[:150],
                    "source": source_num,
                    "verdict": "INVALID SOURCE NUMBER",
                    "supported": False
                })
                unsupported_count += 1
                continue

            chunk_text = chunks[chunk_idx]["text"]
            verification = verify_claim(sentence, chunk_text, embed_model)

            verdict = "SUPPORTED" if verification["supported"] else "NOT SUPPORTED"
            if verification["supported"]:
                supported_count += 1
            else:
                unsupported_count += 1

            results.append({
                "claim": sentence[:150],
                "source": source_num,
                "section": chunks[chunk_idx]["metadata"]["section"],
                "filing_date": chunks[chunk_idx]["metadata"]["filing_date"],
                "keyword_score": verification["keyword_score"],
                "semantic_similarity": verification["semantic_similarity"],
                "verdict": verdict,
                "supported": verification["supported"]
            })

    total = supported_count + unsupported_count
    hallucination_rate = round(unsupported_count / total, 3) if total > 0 else None

    return {
        "total_cited_claims": total,
        "supported": supported_count,
        "unsupported": unsupported_count,
        "hallucination_rate": hallucination_rate,
        "details": results
    }

def filter_answer(answer: str, verification: dict) -> str:
    """
    Remove sentences containing unsupported citations from the answer.
    Only keeps sentences where ALL cited sources are verified as supported.
    """
    if not verification["details"]:
        return answer

    # Find which source numbers had at least one unsupported claim
    unsupported_sources = set()
    for detail in verification["details"]:
        if not detail["supported"]:
            unsupported_sources.add(detail["source"])

    if not unsupported_sources:
        return answer  # Nothing to filter

    # Split answer into sentences and filter
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    filtered = []

    for sentence in sentences:
        source_nums = re.findall(r'\[SOURCE (\d+)\]', sentence)
        if not source_nums:
            # No citation — keep it (it's a general statement)
            filtered.append(sentence)
            continue

        nums = [int(n) for n in source_nums]
        if any(n in unsupported_sources for n in nums):
            # This sentence cites at least one unsupported source — remove it
            continue

        filtered.append(sentence)

    filtered_answer = " ".join(filtered)

    removed = len(sentences) - len(filtered)
    if removed > 0:
        filtered_answer += f"\n\n[{removed} unsupported claim(s) removed by citation verification]"

    return filtered_answer

def print_verification_report(company: str, answer: str, verification: dict):
    print(f"\n{'=' * 70}")
    print(f"VERIFICATION REPORT: {company}")
    print(f"{'=' * 70}")
    print(f"Total cited claims: {verification['total_cited_claims']}")
    print(f"Supported:          {verification['supported']}")
    print(f"Not supported:      {verification['unsupported']}")

    if verification["hallucination_rate"] is not None:
        rate = verification["hallucination_rate"] * 100
        print(f"Hallucination rate: {rate:.1f}%")
    else:
        print(f"Note: {verification.get('note', 'N/A')}")

    print(f"\n--- CLAIM-BY-CLAIM BREAKDOWN ---")
    for detail in verification["details"]:
        status = "✓" if detail["supported"] else "✗"
        print(f"\n{status} [{detail['verdict']}] SOURCE {detail['source']} "
              f"({detail.get('filing_date', 'N/A')} | {detail.get('section', 'N/A')})")
        print(f"  Claim: {detail['claim'][:120]}...")
        if "keyword_score" in detail:
            print(f"  Keyword score: {detail['keyword_score']} | "
                  f"Semantic similarity: {detail['semantic_similarity']}")


if __name__ == "__main__":
    import numpy as np

    print("Loading models...")
    embed_model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)

    question = "Does this company show signs of financial distress or going concern issues?"

    for company in ["Wilko", "Greggs"]:
        print(f"\nQuerying {company}...")
        result = ask(question, company, collection, embed_model)

        verification = verify_answer(result["answer"], result["chunks"], embed_model)
        filtered = filter_answer(result["answer"], verification)

        print(f"\n{'=' * 70}")
        print(f"COMPANY: {company}")
        print(f"{'=' * 70}")
        print(f"\nORIGINAL ANSWER:\n{result['answer'][:300]}...")
        print(f"\nFILTERED ANSWER (unsupported claims removed):\n{filtered}")

        print_verification_report(company, result["answer"], verification)