"""
Step 3: Verify a whole list of companies at once.

Same idea as 02_verify_company.py, but instead of checking one name,
this runs through our full candidate list of companies we believe went
insolvent, and prints the verification signals for each one so we can
confirm we have the correct company number before adding it to our
final evaluation set.

Run with:
    python 03_verify_company_list.py
"""

import os
import time
import requests

API_KEY = os.environ.get("COMPANIES_HOUSE_API_KEY")

if not API_KEY:
    raise RuntimeError("COMPANIES_HOUSE_API_KEY not found in environment.")

SEARCH_URL = "https://api.company-information.service.gov.uk/search/companies"
PROFILE_URL = "https://api.company-information.service.gov.uk/company/{}"

# Our candidate list of companies believed to have gone insolvent.
# We'll verify each one and confirm the correct company number manually.
CANDIDATE_COMPANIES = [
    "Cazoo",
    "Carpetright",
    "Homebase",
    "The Body Shop",
    "Ted Baker",
    "Cath Kidston",
    "Seraphine",
    "SOS Wholesale",
]


def search_company(name: str, items_per_page: int = 5):
    response = requests.get(
        SEARCH_URL,
        params={"q": name, "items_per_page": items_per_page},
        auth=(API_KEY, ""),
    )
    response.raise_for_status()
    return response.json()


def get_company_profile(company_number: str):
    response = requests.get(
        PROFILE_URL.format(company_number),
        auth=(API_KEY, ""),
    )
    response.raise_for_status()
    return response.json()


def verify_candidates(name: str):
    print(f"\n{'=' * 70}")
    print(f"SEARCHING FOR: {name}")
    print(f"{'=' * 70}")

    results = search_company(name)
    items = results.get("items", [])

    if not items:
        print(f"No results found for '{name}'")
        return

    for item in items:
        number = item.get("company_number")

        # Be polite to the API - small pause between calls
        time.sleep(0.3)

        try:
            profile = get_company_profile(number)
        except requests.exceptions.HTTPError as e:
            print(f"Could not fetch profile for {number}: {e}")
            continue

        sic_codes = profile.get("sic_codes", [])
        has_insolvency_history = profile.get("has_insolvency_history", False)

        # Highlight likely matches to make scanning easier
        marker = ">>> LIKELY MATCH <<<" if has_insolvency_history else ""

        print(f"\nName:              {profile.get('company_name')} {marker}")
        print(f"Company number:    {number}")
        print(f"Status:            {profile.get('company_status')}")
        print(f"Incorporated:      {profile.get('date_of_creation')}")
        print(f"SIC codes:         {sic_codes}")
        print(f"Insolvency flag:   {has_insolvency_history}")
        print(f"Address:           {profile.get('registered_office_address')}")


if __name__ == "__main__":
    for company_name in CANDIDATE_COMPANIES:
        verify_candidates(company_name)
        time.sleep(0.5)  # small pause between companies too

    print(f"\n{'=' * 70}")
    print("Done. Look for '>>> LIKELY MATCH <<<' markers above.")
    print("Manually confirm each one matches what you'd expect before")
    print("adding it to the final evaluation list.")
    print(f"{'=' * 70}")