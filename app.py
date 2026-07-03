"""
Redline — UK Financial Risk Intelligence
MSc Portfolio Project · University of Leeds
"""

import streamlit as st
import chromadb
import ollama
import re
import os
from sentence_transformers import SentenceTransformer
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Redline — UK Financial Risk Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background-color: #060B18 !important;
    color: #E2E8F4 !important;
    font-family: 'Inter', sans-serif;
    overflow-x: hidden;
}
[data-testid="stAppViewContainer"] { padding: 0 !important; }
[data-testid="stHeader"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }

@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 8px rgba(255,75,75,0.4); }
    50% { box-shadow: 0 0 24px rgba(255,75,75,0.8), 0 0 48px rgba(255,75,75,0.3); }
}
@keyframes pulse-clean {
    0%, 100% { box-shadow: 0 0 8px rgba(0,212,150,0.4); }
    50% { box-shadow: 0 0 24px rgba(0,212,150,0.8), 0 0 48px rgba(0,212,150,0.3); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0; }
}
@keyframes gridMove {
    0% { background-position: 0 0; }
    100% { background-position: 40px 40px; }
}
@keyframes shimmer {
    0% { background-position: -1000px 0; }
    100% { background-position: 1000px 0; }
}
@keyframes floatBox {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-6px); }
}
@keyframes glowPulse {
    0%, 100% { box-shadow: 0 0 20px rgba(0,212,150,0.15), inset 0 0 20px rgba(0,212,150,0.03); }
    50% { box-shadow: 0 0 40px rgba(0,212,150,0.3), inset 0 0 30px rgba(0,212,150,0.06); }
}
@keyframes glowPulseRed {
    0%, 100% { box-shadow: 0 0 20px rgba(255,75,75,0.15), inset 0 0 20px rgba(255,75,75,0.03); }
    50% { box-shadow: 0 0 40px rgba(255,75,75,0.3), inset 0 0 30px rgba(255,75,75,0.06); }
}

.grid-bg {
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background-image:
        linear-gradient(rgba(0,212,150,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,212,150,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    animation: gridMove 8s linear infinite;
    pointer-events: none; z-index: 0;
}

/* Header */
.redline-header {
    position: sticky; top: 0; z-index: 100;
    background: rgba(6,11,24,0.95); backdrop-filter: blur(12px);
    border-bottom: 1px solid #1E2D4A;
    padding: 0 48px; height: 60px;
    display: flex; align-items: center; justify-content: space-between;
}
.redline-logo {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 20px; font-weight: 600; letter-spacing: -1px;
    display: flex; align-items: center; gap: 8px;
}
.logo-red { color: #FF4B4B; }
.logo-white { color: #E2E8F4; }
.logo-dot {
    width: 8px; height: 8px; background: #FF4B4B;
    border-radius: 50%; flex-shrink: 0;
    animation: pulse-glow 2s ease-in-out infinite;
}
.header-right { display: flex; align-items: center; gap: 20px; }
.header-tag {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; color: #4A6080;
    letter-spacing: 1.5px; text-transform: uppercase;
}
.header-status {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; color: #00D496;
    border: 1px solid rgba(0,212,150,0.3);
    padding: 3px 10px; border-radius: 2px;
    display: flex; align-items: center; gap: 6px;
}
.status-dot {
    width: 5px; height: 5px; background: #00D496;
    border-radius: 50%; animation: blink 1.5s ease-in-out infinite;
}

/* Hero */
.hero-eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; color: #00D496;
    letter-spacing: 3px; text-transform: uppercase;
    margin-bottom: 20px;
    display: flex; align-items: center; gap: 10px;
}
.eyebrow-line { width: 32px; height: 1px; background: #00D496; }
.hero-title {
    font-size: 52px; font-weight: 700;
    line-height: 1.1; letter-spacing: -2px;
    color: #E2E8F4; margin-bottom: 20px;
}
.hero-title .accent { color: #FF4B4B; }
.hero-subtitle {
    font-size: 15px; color: #6B82A0;
    line-height: 1.7; font-weight: 300;
}

/* Floating stat boxes */
.stat-boxes-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: auto auto auto;
    gap: 14px;
    padding: 0;
}
.stat-box {
    background: rgba(13,21,40,0.9);
    border: 1px solid #1E2D4A;
    border-radius: 8px;
    padding: 20px 24px;
    position: relative;
    overflow: hidden;
    transition: transform 0.3s ease, border-color 0.3s ease;
}
.stat-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    border-radius: 8px 8px 0 0;
}
.stat-box.green::before { background: linear-gradient(90deg, #00D496, transparent); }
.stat-box.red::before { background: linear-gradient(90deg, #FF4B4B, transparent); }
.stat-box.blue::before { background: linear-gradient(90deg, #4A9EFF, transparent); }
.stat-box.green {
    animation: floatBox 4s ease-in-out infinite, glowPulse 4s ease-in-out infinite;
}
.stat-box.red {
    animation: floatBox 4s ease-in-out infinite 0.5s, glowPulseRed 4s ease-in-out infinite 0.5s;
}
.stat-box.blue {
    animation: floatBox 4s ease-in-out infinite 1s;
    box-shadow: 0 0 20px rgba(74,158,255,0.1);
}
.stat-box.neutral {
    animation: floatBox 4s ease-in-out infinite 1.5s;
    box-shadow: 0 0 20px rgba(255,255,255,0.05);
}
.stat-box:hover {
    transform: translateY(-4px) !important;
    border-color: #2A3D5A !important;
}
.stat-box-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 36px; font-weight: 600;
    line-height: 1; margin-bottom: 8px;
}
.stat-box-num.green { color: #00D496; }
.stat-box-num.red { color: #FF4B4B; }
.stat-box-num.blue { color: #4A9EFF; }
.stat-box-num.white { color: #E2E8F4; }
.stat-box-lbl {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px; color: #4A6080;
    letter-spacing: 2px; text-transform: uppercase;
    line-height: 1.4;
}
.stat-box-icon {
    position: absolute; top: 16px; right: 16px;
    font-size: 18px; opacity: 0.2;
}
.stat-box-wide {
    grid-column: 1 / -1;
    background: rgba(13,21,40,0.9);
    border: 1px solid #1E2D4A;
    border-radius: 8px;
    padding: 16px 24px;
    display: flex; align-items: center; gap: 16px;
    animation: floatBox 4s ease-in-out infinite 2s;
    box-shadow: 0 0 20px rgba(0,212,150,0.08);
}
.stat-box-wide::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #00D496, #4A9EFF, transparent);
    border-radius: 8px 8px 0 0;
}
.stat-box-wide { position: relative; overflow: hidden; }
.wide-num {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 28px; font-weight: 600; color: #E2E8F4;
}
.wide-sep { width: 1px; height: 32px; background: #1E2D4A; }
.wide-text { flex: 1; }
.wide-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px; color: #4A6080;
    letter-spacing: 2px; text-transform: uppercase;
}
.wide-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; color: #00D496; margin-top: 2px;
}

/* Query section */
.query-section {
    padding: 40px 48px 28px;
    position: relative; z-index: 1;
}
.field-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 9px; color: #4A6080;
    letter-spacing: 2px; text-transform: uppercase; margin-bottom: 8px;
}
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1E2D4A 20%, #1E2D4A 80%, transparent);
    margin: 0 48px;
}

/* Streamlit overrides */
[data-testid="stHorizontalBlock"] {
    padding: 0 48px 0 52px !important;
    gap: 12px !important;
}
[data-testid="stSelectbox"] > div > div {
    background: #0D1528 !important; border: 1px solid #1E2D4A !important;
    border-radius: 3px !important; color: #E2E8F4 !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 14px !important;
}
[data-testid="stSelectbox"] > div > div:hover { border-color: #00D496 !important; }
[data-testid="stTextInput"] > div > div > input {
    background: #0D1528 !important; border: 1px solid #1E2D4A !important;
    border-radius: 3px !important; color: #E2E8F4 !important;
    font-family: 'Inter', sans-serif !important; font-size: 14px !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #00D496 !important;
    box-shadow: 0 0 0 3px rgba(0,212,150,0.1) !important;
}
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #FF4B4B, #CC2A2A) !important;
    color: #fff !important; border: none !important; border-radius: 3px !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 12px !important;
    font-weight: 600 !important; letter-spacing: 2px !important;
    text-transform: uppercase !important; padding: 12px 32px !important;
    width: 100% !important; transition: all 0.2s !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(255,75,75,0.4) !important;
}

/* Answer panel */
.answer-panel {
    background: #0D1528; border: 1px solid #1E2D4A;
    border-radius: 4px; padding: 28px;
    animation: fadeSlideUp 0.4s ease forwards;
}
.panel-header {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px;
    color: #4A6080; letter-spacing: 2px; text-transform: uppercase;
    margin-bottom: 20px; padding-bottom: 14px; border-bottom: 1px solid #1E2D4A;
    display: flex; justify-content: space-between; align-items: center;
}
.verdict-distress {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(255,75,75,0.12); border: 1px solid #FF4B4B;
    color: #FF4B4B; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; font-weight: 600; letter-spacing: 2px;
    padding: 6px 14px; border-radius: 3px; margin-bottom: 20px;
    animation: pulse-glow 2.5s ease-in-out infinite; text-transform: uppercase;
}
.verdict-clean {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(0,212,150,0.1); border: 1px solid #00D496;
    color: #00D496; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; font-weight: 600; letter-spacing: 2px;
    padding: 6px 14px; border-radius: 3px; margin-bottom: 20px;
    animation: pulse-clean 2.5s ease-in-out infinite; text-transform: uppercase;
}
.verdict-unclear {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(100,130,180,0.1); border: 1px solid #4A6080;
    color: #8899BB; font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; font-weight: 600; letter-spacing: 2px;
    padding: 6px 14px; border-radius: 3px; margin-bottom: 20px; text-transform: uppercase;
}
.risk-meter-container {
    margin: 20px 0; padding: 16px;
    background: #060B18; border: 1px solid #1E2D4A; border-radius: 3px;
}
.risk-meter-label {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #4A6080;
    letter-spacing: 2px; text-transform: uppercase; margin-bottom: 10px;
    display: flex; justify-content: space-between;
}
.risk-meter-track {
    height: 6px; background: #1E2D4A; border-radius: 3px; overflow: hidden; width: 100%;
}
.risk-meter-fill {
    height: 100%; border-radius: 3px; transition: width 1s ease; position: relative;
}
.risk-meter-fill::after {
    content: ''; position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
    animation: shimmer 2s infinite;
}
.answer-body {
    font-size: 14px; line-height: 1.8; color: #C4D0E4; font-weight: 300; margin-top: 16px;
}
.chips-row {
    display: flex; flex-wrap: wrap; gap: 8px;
    margin-top: 20px; padding-top: 16px; border-top: 1px solid #1E2D4A;
}
.chip {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px;
    letter-spacing: 1.5px; text-transform: uppercase;
    padding: 5px 12px; border-radius: 2px;
    border: 1px solid #1E2D4A; color: #6B82A0; background: #060B18;
}
.chip span { color: #E2E8F4; }
.chip.ok { border-color: rgba(0,212,150,0.3); color: #00D496; }
.chip.warn { border-color: rgba(255,75,75,0.3); color: #FF4B4B; }

/* Evidence panel */
.evidence-panel {
    background: #0D1528; border: 1px solid #1E2D4A;
    border-radius: 4px; padding: 28px;
    animation: fadeSlideUp 0.5s ease forwards;
    overflow-y: auto; max-height: 700px;
}
.evidence-card {
    background: #060B18; border: 1px solid #1E2D4A;
    border-left: 3px solid #00D496; border-radius: 3px;
    padding: 14px 16px; margin-bottom: 12px;
    transition: all 0.2s ease; cursor: default;
}
.evidence-card:hover {
    border-left-color: #FF4B4B; border-color: #2A3D5A;
    transform: translateX(2px); box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
.evidence-card.danger { border-left-color: #FF4B4B; }
.card-meta {
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 10px; flex-wrap: wrap;
}
.card-num { font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #4A6080; }
.card-section {
    font-family: 'IBM Plex Mono', monospace; font-size: 9px;
    color: #00D496; font-weight: 600; text-transform: uppercase;
}
.card-section.danger { color: #FF4B4B; }
.card-date { font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #4A6080; }
.card-sim { font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #2A3D5A; margin-left: auto; }
.card-text { font-family: 'IBM Plex Mono', monospace; font-size: 11px; color: #6B82A0; line-height: 1.65; }
.highlight-danger { background: rgba(255,75,75,0.15); color: #FF8080; padding: 0 2px; border-radius: 2px; }
.highlight-clean { background: rgba(0,212,150,0.12); color: #00D496; padding: 0 2px; border-radius: 2px; }

/* Footer */
.redline-footer {
    border-top: 1px solid #1E2D4A; padding: 16px 48px;
    font-family: 'IBM Plex Mono', monospace; font-size: 9px; color: #2A3D5A;
    display: flex; justify-content: space-between; align-items: center; letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DB_DIR = "data/chromadb"
COLLECTION_NAME = "insolvency_filings"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"
TOP_K = 8

COMPANIES = {
    "Wilko": {"type": "insolvent", "collapse": "Aug 2023"},
    "Carpetright": {"type": "insolvent", "collapse": "Jul 2024"},
    "Homebase": {"type": "insolvent", "collapse": "Nov 2024"},
    "Ted_Baker": {"type": "insolvent", "collapse": "Mar 2024"},
    "Seraphine": {"type": "insolvent", "collapse": "Jul 2025"},
    "SOS_Wholesale": {"type": "insolvent", "collapse": "Sep 2025"},
    "The_Body_Shop": {"type": "insolvent", "collapse": "Feb 2024"},
    "Cazoo": {"type": "insolvent", "collapse": "May 2024"},
    "Cath_Kidston": {"type": "insolvent", "collapse": "Mar 2023"},
    "Tolent_Construction": {"type": "insolvent", "collapse": "Feb 2023"},
    "Stewart_Milne_Group": {"type": "insolvent", "collapse": "Jan 2024"},
    "Hostmore_(TGI_Fridays)": {"type": "insolvent", "collapse": "Sep 2024"},
    "Leon_Restaurants": {"type": "insolvent", "collapse": "Dec 2025"},
    "English_Architectural_Glazing": {"type": "insolvent", "collapse": "Jun 2025"},
    "Marbank_Construction": {"type": "insolvent", "collapse": "Jan 2025"},
    "Roberts_Bakery": {"type": "insolvent", "collapse": "Oct 2025"},
    "BandM": {"type": "control", "collapse": None},
    "Tapi_Carpets": {"type": "control", "collapse": None},
    "Next_Retail": {"type": "control", "collapse": None},
    "Boohoo": {"type": "control", "collapse": None},
    "Lush_Retail": {"type": "control", "collapse": None},
    "Vertu_Motors": {"type": "control", "collapse": None},
    "White_Stuff": {"type": "control", "collapse": None},
    "Bidfood": {"type": "control", "collapse": None},
    "Willmott_Dixon": {"type": "control", "collapse": None},
    "Kier_Group": {"type": "control", "collapse": None},
    "Barratt_Developments": {"type": "control", "collapse": None},
    "Greggs": {"type": "control", "collapse": None},
    "Pret_A_Manger": {"type": "control", "collapse": None},
    "Warburtons": {"type": "control", "collapse": None},
    "Screwfix": {"type": "control", "collapse": None},
}

DISTRESS_HIGHLIGHTS = [
    "material uncertainty", "insufficient committed financing",
    "cast significant doubt", "going concern doubt",
    "unable to meet", "covenant breach", "insolvency",
    "administration", "emphasis of matter",
]
CLEAN_HIGHLIGHTS = [
    "no material uncertainty", "no material uncertainties",
    "not identified any material", "going concern basis is appropriate",
    "adequate resources", "no significant doubt",
]
DISTRESS_PHRASES = [
    "material uncertainty", "cast significant doubt",
    "insufficient committed financing", "going concern doubt",
    "administration", "insolvency", "covenant breach",
    "material uncertainty related to going concern",
    "emphasis of matter", "qualified opinion",
]
CLEAN_PHRASES = [
    "no material uncertainty", "no material uncertainties",
    "not identified any material", "going concern basis is appropriate",
    "adequate resources to continue", "no significant doubt",
    "concur with the directors", "sufficient liquidity",
]


@st.cache_resource
def load_models():
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION_NAME)
    return embed_model, collection


def retrieve_chunks(query, company, collection, embed_model):
    embedding = embed_model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=embedding, n_results=TOP_K,
        where={"company": company},
        include=["documents", "metadatas", "distances"]
    )
    return [{"text": results["documents"][0][i], "metadata": results["metadatas"][0][i],
             "distance": results["distances"][0][i]} for i in range(len(results["documents"][0]))]


def build_prompt(question, chunks):
    context = "\n\n---\n\n".join([
        f"[SOURCE {i+1}] {c['metadata']['filing_date']} | {c['metadata']['section']}\n{c['text']}"
        for i, c in enumerate(chunks)
    ])
    return f"""You are a senior financial analyst reviewing UK statutory company filings.
Answer the question using ONLY the source excerpts provided.
Cite every specific claim with [SOURCE N]. Be precise and analytical.
Highlight any going concern language, material uncertainties, or financial risk signals found.
If no distress signals exist, state clearly that the filing shows a clean bill of health.

QUESTION: {question}

SOURCES:
{context}

ANSWER:"""


def classify_answer(answer):
    lower = answer.lower()
    sentences = re.split(r'(?<=[.!?])\s+', lower)
    distress, clean = 0, 0
    for s in sentences:
        for p in DISTRESS_PHRASES:
            if p in s:
                negs = ["no ", "not ", "without ", "have not ", "did not "]
                if not any(n in s[max(0, s.find(p)-30):s.find(p)] for n in negs):
                    distress += 1
                    break
        for p in CLEAN_PHRASES:
            if p in s:
                clean += 1
                break
    if distress >= 2:
        return "DISTRESS", min(40 + distress * 12, 95)
    elif clean >= 1 and distress == 0:
        return "NO_DISTRESS", max(5, 25 - clean * 5)
    else:
        return "UNCLEAR", 45


def verify_citations(answer, chunks):
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    total, supported = 0, 0
    for s in sentences:
        for n in re.findall(r'\[SOURCE (\d+)\]', s):
            idx = int(n) - 1
            if idx < len(chunks):
                words = set(re.findall(r'\b[a-z]{4,}\b', s.lower())) - {
                    "this","that","with","from","have","been",
                    "also","which","their","source","notes","states"}
                if words:
                    score = sum(1 for w in words if w in chunks[idx]["text"].lower()) / len(words)
                    if score >= 0.3: supported += 1
            total += 1
    return supported, total


def highlight_text(text):
    result = text[:300]
    for kw in DISTRESS_HIGHLIGHTS:
        result = re.sub(f'({re.escape(kw)})',
                        r'<span class="highlight-danger">\1</span>',
                        result, flags=re.IGNORECASE)
    for kw in CLEAN_HIGHLIGHTS:
        result = re.sub(f'({re.escape(kw)})',
                        r'<span class="highlight-clean">\1</span>',
                        result, flags=re.IGNORECASE)
    return result


def get_company_filings(company):
    chunks_dir = os.path.join("data", "chunks", company)
    if not os.path.exists(chunks_dir):
        return []
    dates = []
    for f in sorted(os.listdir(chunks_dir)):
        if f.endswith("_chunks.json"):
            date = f[:10]
            if date not in dates:
                dates.append(date)
    return dates


# ── RENDER ────────────────────────────────────────────────────────────────────

st.markdown('<div class="grid-bg"></div>', unsafe_allow_html=True)

# Header
st.markdown("""
<div class="redline-header">
    <div class="redline-logo">
        <div class="logo-dot"></div>
        <span class="logo-red">RED</span><span class="logo-white">LINE</span>
    </div>
    <div class="header-right">
        <span class="header-tag">UK Financial Risk Intelligence</span>
        <div class="header-status">
            <div class="status-dot"></div>
            LIVE · 8,675 CHUNKS INDEXED
        </div>
        <span class="header-tag">MSc Portfolio · University of Leeds</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Hero
hero_left, hero_right = st.columns([1, 1])

with hero_left:
    st.markdown("""
    <div style="padding: 64px 24px 48px 48px; position: relative; z-index: 1;">
        <div class="hero-eyebrow">
            <div class="eyebrow-line"></div>
            RAG + Agentic Evaluation System
        </div>
        <div class="hero-title">
            Read the filing.<br>
            Find the <span class="accent">red flags.</span><br>
            Prove it works.
        </div>
        <div class="hero-subtitle">
            Redline reads real UK Companies House filings, answers financial
            risk questions with cited evidence, then verifies every claim
            against the source text — rigorously evaluated against 31 real
            companies including 16 that actually went insolvent.
        </div>
    </div>
    """, unsafe_allow_html=True)

with hero_right:
    st.components.v1.html("""
<!DOCTYPE html>
<html>
<head>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');
*{box-sizing:border-box;margin:0;padding:0;}
html,body{background:#060B18;width:100%;height:100%;}
@keyframes floatBox{0%,100%{transform:translateY(0px)}50%{transform:translateY(-6px)}}
@keyframes glowG{0%,100%{box-shadow:0 0 20px rgba(0,212,150,0.15)}50%{box-shadow:0 0 40px rgba(0,212,150,0.35)}}
@keyframes glowR{0%,100%{box-shadow:0 0 20px rgba(255,75,75,0.15)}50%{box-shadow:0 0 40px rgba(255,75,75,0.35)}}
@keyframes glowB{0%,100%{box-shadow:0 0 20px rgba(74,158,255,0.15)}50%{box-shadow:0 0 40px rgba(74,158,255,0.35)}}
.wrap{padding:48px 48px 48px 24px;display:flex;align-items:center;min-height:400px;}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;width:100%;}
.box{background:rgba(13,21,40,0.95);border:1px solid #1E2D4A;border-radius:8px;padding:22px 24px;position:relative;overflow:hidden;transition:transform 0.3s ease;cursor:default;}
.box:hover{transform:translateY(-4px);border-color:#2A3D5A;}
.box::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;border-radius:8px 8px 0 0;}
.box.g{animation:floatBox 4s ease-in-out infinite,glowG 4s ease-in-out infinite;}.box.g::before{background:linear-gradient(90deg,#00D496,transparent);}
.box.r{animation:floatBox 4s ease-in-out infinite 0.6s,glowR 4s ease-in-out infinite 0.6s;}.box.r::before{background:linear-gradient(90deg,#FF4B4B,transparent);}
.box.b{animation:floatBox 4s ease-in-out infinite 1.2s,glowB 4s ease-in-out infinite 1.2s;}.box.b::before{background:linear-gradient(90deg,#4A9EFF,transparent);}
.box.w{animation:floatBox 4s ease-in-out infinite 1.8s;box-shadow:0 0 20px rgba(255,255,255,0.04);}.box.w::before{background:linear-gradient(90deg,#8899BB,transparent);}
.num{font-family:'IBM Plex Mono',monospace;font-size:38px;font-weight:600;line-height:1;margin-bottom:10px;}
.num.g{color:#00D496}.num.r{color:#FF4B4B}.num.b{color:#4A9EFF}.num.w{color:#E2E8F4}
.lbl{font-family:'IBM Plex Mono',monospace;font-size:9px;color:#4A6080;letter-spacing:2px;text-transform:uppercase;line-height:1.5;}
.icon{position:absolute;top:14px;right:16px;font-size:16px;opacity:0.15;color:#E2E8F4;}
.wide{grid-column:1/-1;background:rgba(13,21,40,0.95);border:1px solid #1E2D4A;border-radius:8px;padding:18px 24px;display:flex;align-items:center;gap:18px;animation:floatBox 4s ease-in-out infinite 2.4s;box-shadow:0 0 30px rgba(0,212,150,0.08);position:relative;overflow:hidden;transition:transform 0.3s ease;}
.wide:hover{transform:translateY(-4px);}
.wide::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;border-radius:8px 8px 0 0;background:linear-gradient(90deg,#00D496,#4A9EFF,transparent);}
.wn{font-family:'IBM Plex Mono',monospace;font-size:30px;font-weight:600;color:#E2E8F4;flex-shrink:0;}
.ws{width:1px;height:36px;background:#1E2D4A;flex-shrink:0;}
.wl{font-family:'IBM Plex Mono',monospace;font-size:9px;color:#4A6080;letter-spacing:2px;text-transform:uppercase;margin-bottom:4px;}
.wb{font-family:'IBM Plex Mono',monospace;font-size:10px;color:#00D496;}
</style>
</head>
<body>
<div class="wrap">
<div class="grid">
<div class="box g"><div class="icon">◈</div><div class="num g">87.1%</div><div class="lbl">Evaluation<br>Accuracy</div></div>
<div class="box r"><div class="icon">⚠</div><div class="num r">16/16</div><div class="lbl">Insolvent Cases<br>Recalled</div></div>
<div class="box b"><div class="icon">◉</div><div class="num b">8,675</div><div class="lbl">Filing Chunks<br>Indexed</div></div>
<div class="box w"><div class="icon">▣</div><div class="num w">31</div><div class="lbl">Companies<br>Analysed</div></div>
<div class="wide"><div class="wn">100%</div><div class="ws"></div><div><div class="wl">Infrastructure</div><div class="wb">Fully local · Zero API cost · Reproducible</div></div></div>
</div>
</div>
</body>
</html>""", height=420, scrolling=False)
    # placeholder to close the with block

# Divider
st.markdown('<div style="height:1px; background: linear-gradient(90deg, transparent, #1E2D4A 20%, #1E2D4A 80%, transparent); margin: 0;"></div>', unsafe_allow_html=True)

# Query
st.markdown('<div class="query-section">', unsafe_allow_html=True)
col_a, col_b, col_c = st.columns([2, 3, 1])
with col_a:
    st.markdown('<div class="field-label">Select Company</div>', unsafe_allow_html=True)
    company = st.selectbox("", options=list(COMPANIES.keys()),
                           format_func=lambda x: x.replace("_", " "),
                           label_visibility="collapsed")
with col_b:
    st.markdown('<div class="field-label">Risk Question</div>', unsafe_allow_html=True)
    question = st.text_input("",
                             value="Does this company show signs of financial distress or going concern issues?",
                             label_visibility="collapsed")
with col_c:
    st.markdown('<div class="field-label">&nbsp;</div>', unsafe_allow_html=True)
    run = st.button("ANALYSE")
st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# Results
if run and question:
    embed_model, collection = load_models()
    company_info = COMPANIES[company]

    with st.spinner("Retrieving filing evidence..."):
        chunks = retrieve_chunks(question, company, collection, embed_model)
    with st.spinner("Analysing with local LLM — this takes ~60 seconds..."):
        response = ollama.chat(model=LLM_MODEL,
                               messages=[{"role": "user",
                                          "content": build_prompt(question, chunks)}])
    answer = response["message"]["content"]
    classification, risk_score = classify_answer(answer)
    supported, total = verify_citations(answer, chunks)
    filing_dates = get_company_filings(company)

    left, right = st.columns([3, 2])

    with left:
        if classification == "DISTRESS":
            badge = '<div class="verdict-distress">⬛ DISTRESS SIGNALS DETECTED</div>'
            meter_color = "linear-gradient(90deg, #FF4B4B, #CC2A2A)"
        elif classification == "NO_DISTRESS":
            badge = '<div class="verdict-clean">▣ NO DISTRESS SIGNALS FOUND</div>'
            meter_color = "linear-gradient(90deg, #00D496, #009E6E)"
        else:
            badge = '<div class="verdict-unclear">◈ INCONCLUSIVE — MANUAL REVIEW ADVISED</div>'
            meter_color = "linear-gradient(90deg, #8899BB, #4A6080)"

        citation_chip_class = "ok" if total > 0 and supported == total else ("warn" if total > 0 else "")
        citation_text = f"{supported}/{total} verified" if total > 0 else "No citations"
        type_class = "warn" if company_info["type"] == "insolvent" else "ok"
        if company_info["collapse"]:
            collapse_chip = f'<div class="chip warn">COLLAPSED <span>{company_info["collapse"]}</span></div>'
        else:
            collapse_chip = ""

        st.markdown(f"""
        <div class="answer-panel">
            <div class="panel-header">
                <span>ANALYST RESPONSE</span>
                <span>{company.replace("_", " ").upper()}</span>
            </div>
            {badge}
            <div class="risk-meter-container">
                <div class="risk-meter-label">
                    <span>RISK SCORE</span><span>{risk_score}/100</span>
                </div>
                <div class="risk-meter-track">
                    <div class="risk-meter-fill" style="width:{risk_score}%; background:{meter_color};"></div>
                </div>
            </div>
            <div class="answer-body">{answer}</div>
            <div class="chips-row">
                <div class="chip {type_class}">TYPE <span>{company_info['type'].upper()}</span></div>
                <div class="chip {citation_chip_class}">CITATIONS <span>{citation_text}</span></div>
                <div class="chip">CHUNKS <span>{len(chunks)}</span></div>
                <div class="chip">RISK SCORE <span>{risk_score}/100</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="evidence-panel">
            <div class="panel-header">
                <span>FILING EVIDENCE</span>
                <span>RETRIEVED SOURCES</span>
            </div>
        """, unsafe_allow_html=True)

        for i, chunk in enumerate(chunks[:6]):
            meta = chunk["metadata"]
            sim = round(1 - chunk["distance"], 2)
            highlighted = highlight_text(chunk["text"])
            is_danger = any(kw in chunk["text"].lower() for kw in DISTRESS_HIGHLIGHTS[:4])
            card_class = "evidence-card danger" if is_danger else "evidence-card"
            section_class = "card-section danger" if is_danger else "card-section"
            st.markdown(f"""
            <div class="{card_class}">
                <div class="card-meta">
                    <span class="card-num">SOURCE {i+1}</span>
                    <span class="{section_class}">{meta['section'][:30]}</span>
                    <span class="card-date">{meta['filing_date']}</span>
                    <span class="card-sim">sim:{sim}</span>
                </div>
                <div class="card-text">{highlighted}...</div>
            </div>
            """, unsafe_allow_html=True)

    # Timeline — fully self-contained iframe
    if filing_dates:
        collapse_date = company_info.get("collapse")
        nodes_html = ""
        for i, date in enumerate(filing_dates):
            is_last = i == len(filing_dates) - 1
            nodes_html += f"""
            <div class="tn">
                <div class="td a"></div>
                <div class="tl">{date}</div>
            </div>
            {"" if is_last else '<div class="tc"></div>'}
            """
        if collapse_date:
            nodes_html += f"""
            <div class="tc" style="background:linear-gradient(90deg,#2A3D5A,#FF4B4B);"></div>
            <div class="tn">
                <div class="td d"></div>
                <div class="tl" style="color:#FF4B4B;">⚠ {collapse_date}</div>
            </div>
            """

        components.html(f"""
<!DOCTYPE html>
<html>
<head>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: #060B18; width: 100%; height: 100%; }}
.wrap {{ padding: 20px 48px 20px; }}
.hdr {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px; color: #4A6080;
    letter-spacing: 2px; text-transform: uppercase;
    margin-bottom: 20px; padding-bottom: 10px;
    border-bottom: 1px solid #1E2D4A;
}}
.row {{ display: flex; align-items: center; flex-wrap: nowrap; overflow-x: auto; }}
.tn {{ display: flex; flex-direction: column; align-items: center; gap: 8px; flex-shrink: 0; }}
.td {{
    width: 16px; height: 16px; border-radius: 50%;
    background: #2A3D5A; border: 3px solid #4A6080;
    flex-shrink: 0;
}}
.td.a {{
    background: #00D496; border-color: #00D496;
    box-shadow: 0 0 14px rgba(0,212,150,0.9);
}}
.td.d {{
    background: #FF4B4B; border-color: #FF4B4B;
    box-shadow: 0 0 14px rgba(255,75,75,0.9);
}}
.tl {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; color: #8899BB;
    white-space: nowrap; font-weight: 500;
}}
.tc {{
    flex: 1; height: 2px; background: #2A3D5A;
    margin-bottom: 24px; min-width: 20px;
}}
</style>
</head>
<body>
<div class="wrap">
    <div class="hdr">FILING TIMELINE — {company.replace("_", " ").upper()}</div>
    <div class="row">{nodes_html}</div>
</div>
</body>
</html>
        """, height=130, scrolling=False)

# Footer
st.markdown("""
<div class="redline-footer">
    <span>REDLINE · MSc Advanced Computer Science · University of Leeds · 2026</span>
    <span>Data: UK Companies House Public API · Not financial advice · 31 companies evaluated</span>
</div>
""", unsafe_allow_html=True)