"""
Step 7: Structure-aware chunking of filing text.

Splits each filing's text into meaningful sections based on the
all-caps section headers that appear in UK statutory accounts.

Output: data/chunks/{company_name}/{filing_date}_chunks.json
Each chunk contains:
  - company: company name
  - filing_date: date of filing
  - section: section name (e.g. "STRATEGIC REPORT")
  - text: the actual section text
  - chunk_index: position within the filing
  - char_count: length of chunk

Run with:
    python 07_chunk_filings.py
"""

import os
import re
import json

TEXT_DIR = os.path.join("data", "text")
CHUNKS_DIR = os.path.join("data", "chunks")

SECTION_HEADERS = [
    "COMPANY INFORMATION",
    "STRATEGIC REPORT",
    "DIRECTORS' REPORT",
    "DIRECTORS REPORT",
    "STATEMENT OF DIRECTORS RESPONSIBILITIES",
    "STATEMENT OF DIRECTORS' RESPONSIBILITIES",
    "INDEPENDENT AUDITOR'S REPORT",
    "INDEPENDENT AUDITORS REPORT",
    "INDEPENDENT AUDITOR'S REPORT TO THE MEMBERS",
    "PROFIT AND LOSS ACCOUNT",
    "INCOME STATEMENT",
    "STATEMENT OF COMPREHENSIVE INCOME",
    "BALANCE SHEET",
    "STATEMENT OF FINANCIAL POSITION",
    "STATEMENT OF CHANGES IN EQUITY",
    "STATEMENT OF CASH FLOWS",
    "CASH FLOW STATEMENT",
    "NOTES TO THE FINANCIAL STATEMENTS",
    "NOTES TO THE ACCOUNTS",
    "GOING CONCERN",
    "PRINCIPAL RISKS AND UNCERTAINTIES",
    "RISK MANAGEMENT",
    "KEY AUDIT MATTERS",
    "MATERIAL UNCERTAINTY RELATED TO GOING CONCERN",
    "EMPHASIS OF MATTER",
    "RELATED PARTY TRANSACTIONS",
    "BORROWINGS",
    "FINANCIAL INSTRUMENTS",
]

COMPANY_NAME_NOISE = [
    "WILKO LIMITED", "B&M EUROPEAN VALUE RETAIL HOLDCO 4 LIMITED",
    "CARPETRIGHT", "HOMEBASE LIMITED", "TED BAKER", "SERAPHINE LIMITED",
    "SOS WHOLESALE LIMITED", "THE BODY SHOP INTERNATIONAL LIMITED",
    "CAZOO", "CATH KIDSTON", "TOLENT CONSTRUCTION LIMITED",
    "STEWART MILNE GROUP LIMITED", "HOSTMORE PLC", "LEON RESTAURANTS LIMITED",
    "ENGLISH ARCHITECTURAL GLAZING LIMITED", "MARBANK CONSTRUCTION LIMITED",
    "ROBERTS BAKERY", "B&M", "TAPI CARPETS", "NEXT RETAIL LIMITED",
    "BOOHOO", "LUSH RETAIL LIMITED", "VERTU MOTORS PLC", "WHITE STUFF LIMITED",
    "BIDFOOD LIMITED", "WILLMOTT DIXON", "KIER GROUP PLC",
    "BARRATT DEVELOPMENTS", "BARRATT REDROW PLC", "GREGGS PLC",
    "PRET A MANGER", "WARBURTONS LIMITED", "SCREWFIX DIRECT LIMITED",
]

MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 4000
OVERLAP_CHARS = 200


def clean_text(text: str) -> str:
    text = re.sub(r"--- PAGE \d+ ---\n?", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_section_header(line: str) -> str | None:
    line_clean = line.strip().upper()

    # Strip known company name prefixes
    for noise in COMPANY_NAME_NOISE:
        if line_clean.startswith(noise):
            line_clean = line_clean[len(noise):].strip()

    line_normalized = re.sub(r"[^A-Z\s]", "", line_clean).strip()

    for header in SECTION_HEADERS:
        header_normalized = re.sub(r"[^A-Z\s]", "", header).strip()
        if line_normalized == header_normalized:
            return header
        if line_normalized.endswith(header_normalized):
            return header

    return None


def split_into_sections(text: str) -> list[dict]:
    lines = text.split("\n")
    sections = []
    current_section = "PREAMBLE"
    current_lines = []

    for line in lines:
        header = detect_section_header(line)
        if header:
            section_text = "\n".join(current_lines).strip()
            if len(section_text) >= MIN_CHUNK_CHARS:
                sections.append({
                    "section": current_section,
                    "text": section_text
                })
            current_section = header
            current_lines = []
        else:
            current_lines.append(line)

    # Don't forget the last section
    section_text = "\n".join(current_lines).strip()
    if len(section_text) >= MIN_CHUNK_CHARS:
        sections.append({
            "section": current_section,
            "text": section_text
        })

    return sections


def split_large_section(section_name: str, text: str) -> list[dict]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [{"section": section_name, "text": text}]

    chunks = []
    start = 0
    part = 1

    while start < len(text):
        chunk_text = text[start:start + MAX_CHUNK_CHARS]

        chunks.append({
            "section": f"{section_name} (part {part})",
            "text": chunk_text.strip()
        })

        advance = max(MAX_CHUNK_CHARS - OVERLAP_CHARS, 1)
        start += advance
        part += 1

        if part > 200:
            break

    return chunks


def chunk_filing(txt_path: str, company_name: str, filing_date: str) -> list[dict]:
    with open(txt_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    cleaned = clean_text(raw_text)
    sections = split_into_sections(cleaned)

    chunks = []
    chunk_index = 0

    for section in sections:
        sub_chunks = split_large_section(section["section"], section["text"])
        for sub in sub_chunks:
            chunks.append({
                "company": company_name,
                "filing_date": filing_date,
                "section": sub["section"],
                "text": sub["text"],
                "chunk_index": chunk_index,
                "char_count": len(sub["text"])
            })
            chunk_index += 1

    return chunks


def process_company(company_name: str):
    text_folder = os.path.join(TEXT_DIR, company_name)
    chunks_folder = os.path.join(CHUNKS_DIR, company_name)
    os.makedirs(chunks_folder, exist_ok=True)

    txt_files = [f for f in os.listdir(text_folder) if f.endswith(".txt")]

    print(f"\n{'=' * 60}")
    print(f"{company_name}")
    print(f"{'=' * 60}")

    for txt_file in sorted(txt_files):
        txt_path = os.path.join(text_folder, txt_file)
        filing_date = txt_file[:10]

        output_file = txt_file.replace(".txt", "_chunks.json")
        output_path = os.path.join(chunks_folder, output_file)

        if os.path.exists(output_path):
            print(f"  Already chunked: {txt_file} — skipping")
            continue

        chunks = chunk_filing(txt_path, company_name, filing_date)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        print(f"  {txt_file[:10]}: {len(chunks)} chunks → {output_path}")


if __name__ == "__main__":
    os.makedirs(CHUNKS_DIR, exist_ok=True)

    # Delete existing chunks so everything re-runs cleanly
    import shutil
    if os.path.exists(CHUNKS_DIR):
        shutil.rmtree(CHUNKS_DIR)
        os.makedirs(CHUNKS_DIR)

    for company_name in sorted(os.listdir(TEXT_DIR)):
        company_folder = os.path.join(TEXT_DIR, company_name)
        if not os.path.isdir(company_folder):
            continue
        process_company(company_name)

    print(f"\n{'=' * 60}")
    print("Chunking complete. Output saved to data/chunks/")
    print(f"{'=' * 60}")