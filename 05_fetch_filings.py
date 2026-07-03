"""
Step 5: Pull filing documents for all companies in our evaluation set.
"""

import os
import time
import requests

API_KEY = os.environ.get("COMPANIES_HOUSE_API_KEY")

if not API_KEY:
    raise RuntimeError("COMPANIES_HOUSE_API_KEY not found in environment.")

BASE_URL = "https://api.company-information.service.gov.uk"

COMPANIES = [
    # --- INSOLVENT ---
    {"name": "Wilko", "number": "00365335", "cutoff": "2023-08-01", "type": "insolvent"},
    {"name": "Carpetright", "number": "02294875", "cutoff": "2024-07-01", "type": "insolvent"},
    {"name": "Homebase", "number": "00533033", "cutoff": "2024-11-01", "type": "insolvent"},
    {"name": "Ted Baker", "number": "02509755", "cutoff": "2024-03-01", "type": "insolvent"},
    {"name": "Seraphine", "number": "04406761", "cutoff": "2025-07-01", "type": "insolvent"},
    {"name": "SOS Wholesale", "number": "08674904", "cutoff": "2025-09-01", "type": "insolvent"},
    {"name": "The Body Shop", "number": "01284170", "cutoff": "2024-02-01", "type": "insolvent"},
    {"name": "Cazoo", "number": "11624245", "cutoff": "2024-05-01", "type": "insolvent"},
    {"name": "Cath Kidston", "number": "02808583", "cutoff": "2023-03-01", "type": "insolvent"},
    {"name": "Tolent Construction", "number": "02450574", "cutoff": "2023-02-01", "type": "insolvent"},
    {"name": "Stewart Milne Group", "number": "SC057709", "cutoff": "2024-01-01", "type": "insolvent"},
    {"name": "Hostmore (TGI Fridays)", "number": "13334853", "cutoff": "2024-09-18", "type": "insolvent"},
    {"name": "Leon Restaurants", "number": "05018441", "cutoff": "2025-12-01", "type": "insolvent"},
    {"name": "English Architectural Glazing", "number": "03978094", "cutoff": "2025-06-01", "type": "insolvent"},
    {"name": "Marbank Construction", "number": "02894161", "cutoff": "2025-01-01", "type": "insolvent"},
    {"name": "Roberts Bakery", "number": "00489069", "cutoff": "2025-10-01", "type": "insolvent"},
    # --- CONTROLS ---
    {"name": "B&M", "number": "08309974", "cutoff": None, "type": "control"},
    {"name": "Tapi Carpets", "number": "09247255", "cutoff": None, "type": "control"},
    {"name": "Next Retail", "number": "04521150", "cutoff": None, "type": "control"},
    {"name": "Boohoo", "number": "05723154", "cutoff": None, "type": "control"},
    {"name": "Lush Retail", "number": "03084750", "cutoff": None, "type": "control"},
    {"name": "Vertu Motors", "number": "05984855", "cutoff": None, "type": "control"},
    {"name": "White Stuff", "number": "02319237", "cutoff": None, "type": "control"},
    {"name": "Bidfood", "number": "00549410", "cutoff": None, "type": "control"},
    {"name": "Willmott Dixon", "number": "00198032", "cutoff": None, "type": "control"},
    {"name": "Kier Group", "number": "02708030", "cutoff": None, "type": "control"},
    {"name": "Barratt Developments", "number": "00604574", "cutoff": None, "type": "control"},
    {"name": "Greggs", "number": "00502851", "cutoff": None, "type": "control"},
    {"name": "Pret A Manger", "number": "11391321", "cutoff": None, "type": "control"},
    {"name": "Warburtons", "number": "00178711", "cutoff": None, "type": "control"},
    {"name": "Screwfix", "number": "03006378", "cutoff": None, "type": "control"},
]

MAX_FILINGS_PER_COMPANY = 4


def get_filing_history(company_number: str):
    url = f"{BASE_URL}/company/{company_number}/filing-history"
    response = requests.get(
        url,
        params={"category": "accounts", "items_per_page": 40},
        auth=(API_KEY, ""),
    )
    response.raise_for_status()
    return response.json()


def download_document(metadata_url: str, company_name: str, filing_date: str, transaction_id: str):
    """
    metadata_url comes directly from links.document_metadata in the filing history.
    We hit that first to find out what formats are available, then download.
    """
    meta = requests.get(metadata_url, auth=(API_KEY, ""))

    if meta.status_code != 200:
        print(f"    Could not get metadata: {meta.status_code}")
        return False

    resources = meta.json().get("resources", {})

     # Prefer PDF, fall back to iXBRL
    if "application/pdf" in resources:
        content_type = "application/pdf"
        ext = "pdf"
    elif "application/xhtml+xml" in resources:
        content_type = "application/xhtml+xml"
        ext = "html"
    else:
        print(f"    No usable format. Available: {list(resources.keys())}")
        return False

    # Download the actual content
    content_url = f"{metadata_url}/content"
    response = requests.get(
        content_url,
        auth=(API_KEY, ""),
        headers={"Accept": content_type},
        allow_redirects=True,
    )

    if response.status_code != 200:
        print(f"    Could not download content: {response.status_code}")
        return False

    folder = os.path.join("data", "raw", company_name.replace(" ", "_").replace("&", "and"))
    os.makedirs(folder, exist_ok=True)
    filename = f"{filing_date}_{transaction_id}.{ext}"
    filepath = os.path.join(folder, filename)

    with open(filepath, "wb") as f:
        f.write(response.content)

    print(f"    Saved: {filepath} ({ext.upper()}, {len(response.content)//1024}KB)")
    return True


def fetch_company_filings(company: dict):
    name = company["name"]
    number = company["number"]
    cutoff = company["cutoff"]

    print(f"\n{'=' * 60}")
    print(f"{name} ({number}) [{company['type']}]")
    print(f"{'=' * 60}")

    try:
        history = get_filing_history(number)
    except requests.exceptions.HTTPError as e:
        print(f"  ERROR fetching filing history: {e}")
        return

    items = history.get("items", [])
    print(f"  Total accounts filings found: {len(items)}")

    downloaded = 0
    for item in items:
        if downloaded >= MAX_FILINGS_PER_COMPANY:
            break

        filing_date = item.get("date", "")
        description = item.get("description", "")
        transaction_id = item.get("transaction_id", "")

        # Get the metadata URL directly from the links field
        metadata_url = item.get("links", {}).get("document_metadata")
        if not metadata_url:
            print(f"  No document_metadata link for {filing_date} — skipping")
            continue

        if cutoff and filing_date >= cutoff:
            print(f"  Skipping {filing_date} — after cutoff {cutoff}")
            continue

        print(f"  Downloading: {filing_date} — {description[:60]}")
        time.sleep(0.5)

        success = download_document(metadata_url, name, filing_date, transaction_id)
        if success:
            downloaded += 1

    print(f"  Done: {downloaded} filing(s) downloaded for {name}")


if __name__ == "__main__":
    import fitz
    import pytesseract
    from PIL import Image
    import io

    pytesseract.pytesseract.tesseract_cmd = r"C:\Users\vvgk0135.DS\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

    path = r"data\raw\Wilko\2022-11-28_MzM1OTY5MDI5OWFkaXF6a2N4.pdf"
    doc = fitz.open(path)
    page = doc[3]  # page 4 — the one you saw in the screenshot

    # Render page as image then OCR it
    mat = fitz.Matrix(2, 2)  # 2x zoom for better OCR quality
    pix = page.get_pixmap(matrix=mat)
    img = Image.open(io.BytesIO(pix.tobytes("png")))

    text = pytesseract.image_to_string(img)
    print(f"Chars extracted: {len(text)}")
    print(f"First 500 chars:\n{text[:500]}")