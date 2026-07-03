"""
Step 4: Verify the healthy control companies.

Same approach as before, but this time we're checking the OPPOSITE
signal - we want has_insolvency_history to be False and status to be
"active", confirming these are genuinely healthy companies suitable
as our comparison group.

Run with:
    python 04_verify_controls.py
"""

import os
import time
import requests

API_KEY = os.environ.get("COMPANIES_HOUSE_API_KEY")

if not API_KEY:
    raise RuntimeError("COMPANIES_HOUSE_API_KEY not found in environment.")

SEARCH_URL = "https://api.company-information.service.gov.uk/search/companies"
PROFILE_URL = "https://api.company-information.service.gov.uk/company/{}"

# Our 15 healthy control companies, roughly sector-matched to the
# insolvent companies in our evaluation set.
CONTROL_COMPANIES = [
    "B&M Retail",
    "Tapi Carpets",
    "Next Retail",
    "Boohoo Group",
    "Lush Retail",
    "Vertu Motors",
    "White Stuff",
    "Bidfood",
    "Willmott Dixon",
    "Kier Group",
    "Barratt Developments",
    "Greggs",
    "Pret A Manger",
    "Warburtons",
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
        time.sleep(0.3)

        try:
            profile = get_company_profile(number)
        except requests.exceptions.HTTPError as e:
            print(f"Could not fetch profile for {number}: {e}")
            continue

        sic_codes = profile.get("sic_codes", [])
        has_insolvency_history = profile.get("has_insolvency_history", False)
        status = profile.get("company_status")

        # For controls we want active status AND no insolvency history
        is_good_control = (status == "active") and (not has_insolvency_history)
        marker = ">>> GOOD CONTROL CANDIDATE <<<" if is_good_control else ""

        print(f"\nName:              {profile.get('company_name')} {marker}")
        print(f"Company number:    {number}")
        print(f"Status:            {status}")
        print(f"Incorporated:      {profile.get('date_of_creation')}")
        print(f"SIC codes:         {sic_codes}")
        print(f"Insolvency flag:   {has_insolvency_history}")
        print(f"Address:           {profile.get('registered_office_address')}")


if __name__ == "__main__":
    for company_name in CONTROL_COMPANIES:
        verify_candidates(company_name)
        time.sleep(0.5)

    print(f"\n{'=' * 70}")
    print("Done. Look for '>>> GOOD CONTROL CANDIDATE <<<' markers above.")
    print("Manually confirm each is the right entity (check address/SIC")
    print("code matches the real company) before adding to final list.")
    print(f"{'=' * 70}")