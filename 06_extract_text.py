"""
Step 6: Extract text from downloaded PDF filings using OCR.

Companies House PDFs store pages as images, not extractable text.
We use Tesseract OCR (via pytesseract) to read each page image.

This is slow (~30-60 seconds per filing) but produces real text.
Progress is saved per file so you can stop and resume safely.

Run with:
    python 06_extract_text.py
"""

import os
import fitz  # pymupdf
import pytesseract
from PIL import Image
import io

# Path to Tesseract - adjust if yours is different
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\vvgk0135.DS\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

RAW_DIR = os.path.join("data", "raw")
TEXT_DIR = os.path.join("data", "text")

# Zoom factor for rendering — higher = better OCR but slower
# 2x is a good balance for these filings
ZOOM = 2

# Minimum chars to consider a page worth keeping
MIN_PAGE_CHARS = 50


def ocr_pdf(pdf_path: str) -> str:
    """
    OCR every page of a PDF and return combined text.
    """
    doc = fitz.open(pdf_path)
    mat = fitz.Matrix(ZOOM, ZOOM)
    pages_text = []

    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(matrix=mat)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img)

        if len(text.strip()) >= MIN_PAGE_CHARS:
            pages_text.append(f"--- PAGE {page_num + 1} ---\n{text}")

    return "\n\n".join(pages_text)


def process_company_folder(company_folder: str, company_name: str):
    print(f"\n{'=' * 60}")
    print(f"{company_name}")
    print(f"{'=' * 60}")

    pdf_files = [f for f in os.listdir(company_folder) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"  No PDFs found — skipping")
        return

    output_folder = os.path.join(TEXT_DIR, company_name)
    os.makedirs(output_folder, exist_ok=True)

    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(company_folder, pdf_file)
        txt_filename = pdf_file.replace(".pdf", ".txt")
        txt_path = os.path.join(output_folder, txt_filename)

        # Skip if already done — safe to re-run
        if os.path.exists(txt_path) and os.path.getsize(txt_path) > 100:
            print(f"  Already extracted: {pdf_file} — skipping")
            continue

        file_size_kb = os.path.getsize(pdf_path) // 1024
        print(f"  OCR-ing: {pdf_file} ({file_size_kb}KB) — this may take a minute...")

        try:
            text = ocr_pdf(pdf_path)
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        char_count = len(text.strip())

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"    Done: {char_count:,} chars extracted → {txt_path}")

if __name__ == "__main__":
    # Clear old empty txt files from previous failed attempt
    print("Clearing old empty extraction files...")
    for company_name in os.listdir(TEXT_DIR):
        company_text_folder = os.path.join(TEXT_DIR, company_name)
        if not os.path.isdir(company_text_folder):
            continue
        for txt_file in os.listdir(company_text_folder):
            txt_path = os.path.join(company_text_folder, txt_file)
            if os.path.getsize(txt_path) < 100:
                os.remove(txt_path)

    os.makedirs(TEXT_DIR, exist_ok=True)

    company_folders = sorted(os.listdir(RAW_DIR))

    for company_name in company_folders:
        company_folder = os.path.join(RAW_DIR, company_name)
        if not os.path.isdir(company_folder):
            continue
        process_company_folder(company_folder, company_name)

    print(f"\n{'=' * 60}")
    print("OCR extraction complete.")
    print(f"Output saved to: {TEXT_DIR}")
    print(f"{'=' * 60}")