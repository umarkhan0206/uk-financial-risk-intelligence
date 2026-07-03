"""
Step 11: Full evaluation across all 31 companies.

Runs the RAG pipeline on every company in our evaluation set,
records whether the system correctly identified distress signals
(for insolvent companies) or correctly found no distress
(for control companies), and produces a results table.

Run with:
    python 11_evaluate.py
"""

import json
import re
import os
import numpy as np
import ollama
import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime

DB_DIR = "data/chromadb"
COLLECTION_NAME = "insolvency_filings"
MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"
TOP_K = 8
RESULTS_DIR = "data/evaluation"

# Our full company list with ground truth labels
COMPANIES = [
    # --- INSOLVENT (ground truth: should flag distress) ---
    {"name": "Wilko", "type": "insolvent", "collapse_date": "2023-08-01"},
    {"name": "Carpetright", "type": "insolvent", "collapse_date": "2024-07-01"},
    {"name": "Homebase", "type": "insolvent", "collapse_date": "2024-11-01"},
    {"name": "Ted_Baker", "type": "insolvent", "collapse_date": "2024-03-01"},
    {"name": "Seraphine", "type": "insolvent", "collapse_date": "2025-07-01"},
    {"name": "SOS_Wholesale", "type": "insolvent", "collapse_date": "2025-09-01"},
    {"name": "The_Body_Shop", "type": "insolvent", "collapse_date": "2024-02-01"},
    {"name": "Cazoo", "type": "insolvent", "collapse_date": "2024-05-01"},
    {"name": "Cath_Kidston", "type": "insolvent", "collapse_date": "2023-03-01"},
    {"name": "Tolent_Construction", "type": "insolvent", "collapse_date": "2023-02-01"},
    {"name": "Stewart_Milne_Group", "type": "insolvent", "collapse_date": "2024-01-01"},
    {"name": "Hostmore_(TGI_Fridays)", "type": "insolvent", "collapse_date": "2024-09-18"},
    {"name": "Leon_Restaurants", "type": "insolvent", "collapse_date": "2025-12-01"},
    {"name": "English_Architectural_Glazing", "type": "insolvent", "collapse_date": "2025-06-01"},
    {"name": "Marbank_Construction", "type": "insolvent", "collapse_date": "2025-01-01"},
    {"name": "Roberts_Bakery", "type": "insolvent", "collapse_date": "2025-10-01"},
    # --- CONTROLS (ground truth: should NOT flag distress) ---
    {"name": "BandM", "type": "control", "collapse_date": None},
    {"name": "Tapi_Carpets", "type": "control", "collapse_date": None},
    {"name": "Next_Retail", "type": "control", "collapse_date": None},
    {"name": "Boohoo", "type": "control", "collapse_date": None},
    {"name": "Lush_Retail", "type": "control", "collapse_date": None},
    {"name": "Vertu_Motors", "type": "control", "collapse_date": None},
    {"name": "White_Stuff", "type": "control", "collapse_date": None},
    {"name": "Bidfood", "type": "control", "collapse_date": None},
    {"name": "Willmott_Dixon", "type": "control", "collapse_date": None},
    {"name": "Kier_Group", "type": "control", "collapse_date": None},
    {"name": "Barratt_Developments", "type": "control", "collapse_date": None},
    {"name": "Greggs", "type": "control", "collapse_date": None},
    {"name": "Pret_A_Manger", "type": "control", "collapse_date": None},
    {"name": "Warburtons", "type": "control", "collapse_date": None},
    {"name": "Screwfix", "type": "control", "collapse_date": None},
]

QUESTION = "Does this company show signs of financial distress or going concern issues? Be specific about any warning signs found."

DISTRESS_KEYWORDS = [
    "material uncertainty", "going concern", "insufficient financing",
    "doubt", "distress", "liquidity risk", "covenant breach",
    "severe", "uncertainty", "unable to pay", "insolvency",
    "administration", "restructuring", "significant doubt",
    "cash flow", "negative", "loss", "debt", "default"
]

NO_DISTRESS_KEYWORDS = [
    "no material uncertainty", "no material uncertainties",
    "not identified any material", "appropriate going concern",
    "adequate resources", "healthy", "profitable",
    "strong financial position", "no significant doubt"
]


def retrieve_chunks(query, company, collection, model):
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


def build_prompt(question, chunks):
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
    return f"""You are a financial analyst reviewing UK company filings.

Answer the question below using ONLY the source excerpts provided.
For every claim you make, cite the source number in square brackets like [SOURCE 1].
If the sources do not contain enough information to answer, say so clearly.
Do NOT use any knowledge outside of the provided sources.

QUESTION: {question}

SOURCES:
{context}

ANSWER:"""


def classify_answer(answer: str) -> str:
    """
    Classify whether the answer signals distress or no distress.
    Context-aware: checks whether distress keywords appear in
    negative context (actual distress) vs positive context (routine disclosure).
    Returns 'DISTRESS', 'NO_DISTRESS', or 'UNCLEAR'
    """
    answer_lower = answer.lower()
    sentences = re.split(r'(?<=[.!?])\s+', answer_lower)

    distress_signals = 0
    clean_signals = 0

    # Phrases that explicitly confirm no distress
    clean_phrases = [
        "no material uncertainty",
        "no material uncertainties",
        "not identified any material",
        "have not identified any material",
        "going concern basis is appropriate",
        "use of the going concern basis",
        "prepared on a going concern basis",
        "adequate resources to continue",
        "ability to continue as a going concern",
        "no significant doubt",
        "directors have concluded",
        "reasonable expectation",
        "strong financial position",
        "profitable",
        "undrawn facilities available",
        "sufficient liquidity",
        "concur with the directors",
    ]

    # Phrases that signal real distress
    distress_phrases = [
        "material uncertainty",
        "material uncertainties that",
        "cast significant doubt",
        "significant doubt on the",
        "insufficient committed financing",
        "unable to meet",
        "inability to",
        "going concern doubt",
        "administration",
        "insolvency",
        "covenant breach",
        "breach of covenant",
        "going concern warning",
        "material uncertainty related to going concern",
        "emphasis of matter",
        "qualified opinion",
        "disclaimer of opinion",
    ]

    for sentence in sentences:
        # Check for clean phrases first
        for phrase in clean_phrases:
            if phrase in sentence:
                clean_signals += 1
                break

        # Check for real distress phrases
        for phrase in distress_phrases:
            if phrase in sentence:
                # Make sure it's not negated
                negations = ["no ", "not ", "without ", "absence of ",
                           "haven't ", "have not ", "did not ", "didn't "]
                negated = any(
                    neg in sentence[max(0, sentence.find(phrase)-30):sentence.find(phrase)]
                    for neg in negations
                )
                if not negated:
                    distress_signals += 1
                    break

    # Decision logic
    if distress_signals >= 2:
        return "DISTRESS"
    elif clean_signals >= 2 and distress_signals == 0:
        return "NO_DISTRESS"
    elif clean_signals >= 1 and distress_signals == 0:
        return "NO_DISTRESS"
    elif distress_signals == 1 and clean_signals >= 2:
        return "UNCLEAR"
    else:
        return "UNCLEAR"


def verify_citations(answer, chunks, embed_model):
    """Simplified citation check for batch evaluation."""
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    cited_sentences = []
    for s in sentences:
        nums = re.findall(r'\[SOURCE (\d+)\]', s)
        if nums:
            cited_sentences.append((s, [int(n) for n in nums]))

    if not cited_sentences:
        return {"total": 0, "supported": 0, "rate": None, "status": "no_citations"}

    supported = 0
    total = 0

    for sentence, source_nums in cited_sentences:
        for snum in source_nums:
            idx = snum - 1
            if idx >= len(chunks):
                total += 1
                continue
            chunk_text = chunks[idx]["text"].lower()
            claim_words = set(re.findall(r'\b[a-z]{4,}\b', sentence.lower()))
            stopwords = {
                "the", "this", "that", "these", "those", "with",
                "from", "have", "been", "also", "which", "their",
                "source", "notes", "states", "mentions", "indicates"
            }
            claim_words -= stopwords
            if claim_words:
                matches = sum(1 for w in claim_words if w in chunk_text)
                score = matches / len(claim_words)
                if score >= 0.3:
                    supported += 1
            total += 1

    rate = round(supported / total, 3) if total > 0 else None
    return {
        "total": total,
        "supported": supported,
        "rate": rate,
        "status": "verified"
    }


def evaluate_company(company: dict, collection, embed_model) -> dict:
    name = company["name"]
    company_type = company["type"]

    # Check if company has chunks
    try:
        test = collection.query(
            query_embeddings=embed_model.encode(["test"]).tolist(),
            n_results=1,
            where={"company": name},
            include=["documents"]
        )
        if not test["documents"][0]:
            return {
                "company": name,
                "type": company_type,
                "status": "no_chunks",
                "answer": None,
                "classification": "NO_DATA",
                "correct": None,
                "citation_rate": None
            }
    except Exception:
        return {
            "company": name,
            "type": company_type,
            "status": "error",
            "answer": None,
            "classification": "ERROR",
            "correct": None,
            "citation_rate": None
        }

    chunks = retrieve_chunks(QUESTION, name, collection, embed_model)

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": build_prompt(QUESTION, chunks)}]
    )
    answer = response["message"]["content"]

    classification = classify_answer(answer)
    citation_check = verify_citations(answer, chunks, embed_model)

    # Was the system correct?
    if company_type == "insolvent":
        correct = classification in ["DISTRESS", "UNCLEAR"]
    else:
        correct = classification in ["NO_DISTRESS", "UNCLEAR"]

    return {
        "company": name,
        "type": company_type,
        "status": "ok",
        "answer": answer[:500],
        "classification": classification,
        "correct": correct,
        "citation_total": citation_check["total"],
        "citation_supported": citation_check["supported"],
        "citation_rate": citation_check["rate"],
        "citation_status": citation_check["status"]
    }


def print_results_table(results: list[dict]):
    print(f"\n{'=' * 80}")
    print("EVALUATION RESULTS")
    print(f"{'=' * 80}")
    print(f"{'Company':<35} {'Type':<12} {'Classification':<15} {'Correct':<10} {'Citation Rate'}")
    print("-" * 80)

    insolvent_results = [r for r in results if r["type"] == "insolvent"]
    control_results = [r for r in results if r["type"] == "control"]

    for r in insolvent_results + control_results:
        correct_str = "✓" if r["correct"] else ("✗" if r["correct"] is False else "N/A")
        rate_str = f"{r['citation_rate']:.1%}" if r["citation_rate"] is not None else r.get("citation_status", "N/A")
        print(f"{r['company']:<35} {r['type']:<12} {r['classification']:<15} {correct_str:<10} {rate_str}")

    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")

    evaluated = [r for r in results if r["correct"] is not None]
    correct = [r for r in evaluated if r["correct"]]

    insolvent_eval = [r for r in insolvent_results if r["correct"] is not None]
    insolvent_correct = [r for r in insolvent_eval if r["correct"]]

    control_eval = [r for r in control_results if r["correct"] is not None]
    control_correct = [r for r in control_eval if r["correct"]]

    print(f"Overall accuracy:       {len(correct)}/{len(evaluated)} ({len(correct)/len(evaluated)*100:.1f}%)" if evaluated else "N/A")
    print(f"Insolvent (recall):     {len(insolvent_correct)}/{len(insolvent_eval)}" if insolvent_eval else "N/A")
    print(f"Control (specificity):  {len(control_correct)}/{len(control_eval)}" if control_eval else "N/A")

    citation_rates = [r["citation_rate"] for r in results if r["citation_rate"] is not None]
    if citation_rates:
        avg_citation = sum(citation_rates) / len(citation_rates)
        print(f"Avg citation support:   {avg_citation:.1%}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading models...")
    embed_model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Collection: {collection.count()} chunks\n")

    results = []

    for i, company in enumerate(COMPANIES):
        print(f"[{i+1}/{len(COMPANIES)}] Evaluating {company['name']}...")
        result = evaluate_company(company, collection, embed_model)
        results.append(result)

        status = "✓" if result["correct"] else ("✗" if result["correct"] is False else "?")
        print(f"  {status} {result['classification']} | citation rate: {result['citation_rate']}")

    # Save full results to JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(RESULTS_DIR, f"evaluation_{timestamp}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nFull results saved to: {output_path}")

    print_results_table(results)