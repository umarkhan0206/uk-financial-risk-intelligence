"""
Step 2: Verify a company match before trusting it.

We learned from the Wilko case that searching by name can return several
similarly-named companies, and the one we actually want isn't always the
top result or the "obvious" one.

This script searches for a company name, then for each result fetches
extra detail (sector, incorporation date, full address) so you can
manually confirm which one is the real match before we add it to our
evaluation list.

Run with:
    python 02_verify_company.py
"""

import os
import requests

API_KEY = os.environ.get("COMPANIES_HOUSE_API_KEY")

if not API_KEY:
    raise RuntimeError("COMPANIES_HOUSE_API_KEY not found in environment.")

SEARCH_URL = "https://api.company-information.service.gov.uk/search/companies"
PROFILE_URL = "https://api.company-information.service.gov.uk/company/{}"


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
    results = search_company(name)
    items = results.get("items", [])

    if not items:
        print(f"No results found for '{name}'")
        return

    print(f"Found {len(items)} candidates for '{name}':\n")

    for item in items:
        number = item.get("company_number")
        profile = get_company_profile(number)

        sic_codes = profile.get("sic_codes", [])
        has_insolvency_history = profile.get("has_insolvency_history", False)

        print(f"Name:              {profile.get('company_name')}")
        print(f"Company number:    {number}")
        print(f"Status:            {profile.get('company_status')}")
        print(f"Incorporated:      {profile.get('date_of_creation')}")
        print(f"SIC codes:         {sic_codes}")
        print(f"Insolvency flag:   {has_insolvency_history}")
        print(f"Address:           {profile.get('registered_office_address')}")
        print("-" * 60)


if __name__ == "__main__":
    verify_candidates("Wilko")