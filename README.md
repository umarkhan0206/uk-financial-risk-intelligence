# Redline — UK Financial Risk Intelligence

> A RAG system that reads real UK company filings, answers financial risk questions with cited evidence, then rigorously evaluates itself against companies that actually went insolvent.

**[Live Demo](#demo) · [Evaluation Results](#evaluation) · [How It Works](#architecture)**

---

## The Honest Finding First

Before building anything, I tested the core assumption: *do UK company financial filings show warning signs before the public already knows a company is in trouble?*

I checked 4 real cases manually (Wilko, Cazoo, Carpetright, Roberts Bakery) against their last filed accounts and the public timeline of news coverage.

**The answer: largely no.** Filings did not provide a meaningfully early warning ahead of public knowledge in any of the 4 cases. In one case (Cazoo), the company became too distressed to file at all. In another (Roberts Bakery), a one-off insurance payout made the most recent filing look like a recovery when the underlying business was still in serious trouble.

This matters. Most portfolio RAG projects skip this kind of check and just build the demo. I tested the assumption first, found it didn't fully hold, and built the project around what's actually true rather than what sounds most impressive.

**The reframed question this project answers:** Can a RAG system reliably extract and verify financial distress signals from UK statutory filings, with the same rigour a trained analyst would apply — and how does filing data actually perform as a risk signal?

---

## What This Project Demonstrates

This is not a toy chatbot over a PDF. It is:

1. **A real data pipeline** — pulling live filings from UK Companies House public API, OCR-ing image-based PDFs, chunking by document structure (not arbitrary fixed windows)
2. **A production-style RAG system** — structure-aware chunking, sentence-transformer embeddings, ChromaDB vector search, local LLM inference via Ollama (zero API cost, fully reproducible)
3. **A citation verification layer** — programmatically checks whether the LLM's claims are actually supported by the chunks it cites, catching hallucination independently of model confidence
4. **A rigorous evaluation** — tested against 31 real companies (16 that actually went insolvent, 15 healthy controls), not a vague "it works" demo

The methodology is the same shape as my MedIntent project: build it, test it honestly, report what you actually found.

---

## Evaluation Results

### Run 1 — Broad Classifier

| Metric | Result |
|--------|--------|
| Overall accuracy | 77.4% (24/31) |
| Insolvent recall | 16/16 (100%) |
| Control specificity | 8/15 (53%) |

**Finding:** Perfect recall but too many false positives — the classifier fired on routine going concern language that appears even in healthy company filings.

### Run 2 — Refined Classifier

| Metric | Result |
|--------|--------|
| Overall accuracy | 87.1% (27/31) |
| Insolvent recall | 14/16 (87.5%) |
| Control specificity | 13/15 (87%) |
| Avg citation support rate | 84.1% |

**Finding:** Tighter classifier improved specificity significantly at the cost of 2 insolvent cases. Both missed cases (The Body Shop, Cath Kidston) had stale or limited pre-collapse filings — consistent with the filing lag finding from the sanity check.

### The 4 Errors — Explained

| Company | Type | Classification | Why |
|---------|------|---------------|-----|
| The Body Shop | Insolvent | NO_DISTRESS | Last filing (Sept 2023) pre-dated Feb 2024 collapse by only 5 months — language looked clean |
| Cath Kidston | Insolvent | NO_DISTRESS | Last available filing was 2018 — 5 years stale relative to 2023 collapse |
| Lush Retail | Control | DISTRESS | Unusually transparent risk disclosure language in accounts despite healthy financials |
| Willmott Dixon | Control | DISTRESS | Large construction group with detailed downside scenario disclosures — classifier over-triggered |

These errors are consistent and explainable — which is more valuable than a clean number that hides its failure modes.

### Citation Hallucination

The local LLM (Llama 3.2 3B) sometimes makes claims without properly citing sources, or cites sources that don't support the claim. The citation verification layer caught this:

- **Without verification**: hallucination rate varied 0–33% per query
- **With verification**: unsupported claims flagged and excluded from final answer shown to user
- **Key finding**: Small local models follow citation format instructions inconsistently — 8 of 31 queries returned answers with zero citations, classified as "unverifiable" rather than assumed correct

---

## Architecture

```
Companies House API
        │
        ▼
Filing downloader (05_fetch_filings.py)
  - Per-company API calls with date cutoffs
  - PDF download via document metadata links
        │
        ▼
OCR text extraction (06_extract_text.py)
  - Tesseract OCR (filings are image-based PDFs)
  - 109k–900k chars per filing
        │
        ▼
Structure-aware chunking (07_chunk_filings.py)
  - Detects all-caps section headers
  - Preserves: STRATEGIC REPORT, GOING CONCERN,
    AUDITOR'S REPORT, NOTES TO ACCOUNTS etc.
  - Splits large sections with overlap
  - Output: 8,675 chunks across 31 companies
        │
        ▼
Embedding + vector store (08_embed_chunks.py)
  - all-MiniLM-L6-v2 (local, free)
  - ChromaDB persistent store
  - Cosine similarity search
        │
        ▼
RAG answer layer (09_rag_query.py)
  - Company-filtered retrieval (TOP_K=8)
  - Llama 3.2 via Ollama (local, zero cost)
  - Forced citation format [SOURCE N]
        │
        ▼
Citation verification (10_verify_citations.py)
  - Keyword overlap scoring
  - Semantic similarity check
  - Filters unsupported claims from final answer
        │
        ▼
Evaluation (11_evaluate.py)
  - Context-aware distress classifier
  - Precision/recall across 31 companies
  - Per-company error analysis
        │
        ▼
Streamlit demo (app.py)
  - Real-time filing analysis
  - Keyword highlighting in evidence
  - Risk score meter
  - Filing timeline visualisation
```

---

## Company Evaluation Set

### Insolvent Companies (16)

| Company | Sector | Collapse | Notes |
|---------|--------|---------|-------|
| Wilko | Retail | Aug 2023 | Going concern language in 2022 filing |
| Carpetright | Flooring retail | Jul 2024 | Multi-year losses before collapse |
| Homebase | Home retail | Nov 2024 | £84m loss two years before collapse |
| Ted Baker | Fashion | Mar 2024 | Clean prior to collapse |
| Seraphine | Fashion | Jul 2025 | Operating losses £8m |
| SOS Wholesale | Wholesale | Sep 2025 | Revenue falling, costs rising |
| The Body Shop | Beauty retail | Feb 2024 | Rescued via pre-pack — filing looked clean |
| Cazoo | Automotive | May 2024 | Never filed final accounts |
| Cath Kidston | Lifestyle retail | Mar 2023 | Last filing 2018 — stale |
| Tolent Construction | Construction | Feb 2023 | Going concern flagged in filings |
| Stewart Milne Group | Housebuilding | Jan 2024 | Rising interest rates, falling sales |
| Hostmore (TGI Fridays) | Hospitality | Sep 2024 | Listed company, full audited accounts |
| Leon Restaurants | Hospitality | Dec 2025 | CVA (different outcome type) |
| English Architectural Glazing | Construction | Jun 2025 | £24m owed to creditors |
| Marbank Construction | Construction | Jan 2025 | Profitable prior year masked decline |
| Roberts Bakery | Food manufacturing | Oct 2025 | Insurance payout masked distress |

### Control Companies (15)

Sector-matched healthy companies: B&M, Tapi Carpets, Next Retail, Boohoo, Lush Retail, Vertu Motors, White Stuff, Bidfood, Willmott Dixon, Kier Group, Barratt Developments, Greggs, Pret A Manger, Warburtons, Screwfix

---

## Key Technical Decisions (and Why)

**Plain Python, no LangChain** — for a portfolio project where the evaluation is the selling point, hand-rolling the retrieval pipeline means being able to explain every line. Framework magic is a liability when someone asks "what does your system actually do here?"

**Local LLM (Llama 3.2 via Ollama)** — zero cost, fully reproducible, no API key dependency. The higher hallucination rate of small local models is a feature for evaluation purposes: it gives the citation verification layer real work to do, producing a more honest assessment of what the system can and cannot be trusted to say.

**Structure-aware chunking** — financial filings have real structure (Directors Report, Auditor Opinion, Going Concern, Notes to Accounts). Throwing that away and chunking at fixed character counts would be the "toy RAG" mistake this project is designed to avoid.

**Citation verification as a first-class component** — not an afterthought. Based on the MedIntent lesson: don't trust a clean metric, stress-test it properly.

---

## Limitations (Documented Honestly)

1. **Filing lag** — UK annual accounts have up to 9 months filing lag after year-end. By the time a concerning filing is available to read, market events have often already moved on. This system extracts distress signals from filings; it does not predict distress ahead of public knowledge.

2. **OCR quality** — Companies House PDFs are image-based, not text-extractable. Tesseract OCR introduces noise (especially in financial tables and small font footnotes). Section header detection misses headers that appear mid-page without clean line breaks.

3. **Local LLM limitations** — Llama 3.2 3B inconsistently follows citation format instructions. 8/31 queries returned zero citations, classified as unverifiable. A larger model (e.g. Claude or GPT-4) would produce more consistent citation behaviour but at API cost and reduced reproducibility.

4. **Evaluation set size** — 31 companies is sufficient for a directional evaluation but too small for statistically robust precision/recall claims. Results should be interpreted as indicative, not definitive.

---

## Setup

```bash
# Clone and install
git clone https://github.com/yourusername/redline
cd redline
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Install Tesseract OCR (Windows)
# Download from: https://github.com/UB-Mannheim/tesseract/wiki

# Install Ollama and pull model
# Download from: https://ollama.com
ollama pull llama3.2

# Set Companies House API key
setx COMPANIES_HOUSE_API_KEY "your-key-here"

# Run the full pipeline
python 05_fetch_filings.py      # Download filings
python 06_extract_text.py       # OCR extraction
python 07_chunk_filings.py      # Structure-aware chunking
python 08_embed_chunks.py       # Embed + index
python 11_evaluate.py           # Run evaluation

# Launch demo
python -m streamlit run app.py
```

---

## Requirements

```
sentence-transformers
chromadb
ollama
streamlit
pymupdf
pytesseract
pillow
requests
```

---

## About

MSc Advanced Computer Science · University of Leeds · 2026

Built as a commercial-domain complement to [MedIntent](https://github.com/yourusername/medical-intent-classifier) — demonstrating the same "don't trust a clean metric, stress-test it properly" methodology applied to financial document analysis.

The methodology transfers across domains even when the demo shows only one use case: RAG architecture, citation verification, honest evaluation reporting, and documented failure analysis are skills that apply equally to credit risk, audit technology, RegTech, and general LLM engineering roles.

---

*Data sourced from UK Companies House public API · Not financial advice · All company information is publicly available statutory data*
