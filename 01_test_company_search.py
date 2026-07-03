"""
Step 1: Prove the basic connection works.

Given a company name, search Companies House and print back the
matching company number(s). This confirms:
  - Your API key is valid and being read correctly from the environment
  - You can successfully talk to the Companies House API
  - You understand the shape of the data coming back

Run this with:
    python 01_test_company_search.py
"""

import os
import requests

API_KEY = os.environ.get("COMPANIES_HOUSE_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "COMPANIES_HOUSE_API_KEY not found in environment variables. "
        "Make sure you ran `setx COMPANIES_HOUSE_API_KEY \"your-key\"` "
        "and opened a NEW terminal window afterwards."
    )

SEARCH_URL = "https://api.company-information.service.gov.uk/search/companies"


def search_company(name: str, items_per_page: int = 5):
    """
    Search Companies House for a company by name.

    Companies House uses HTTP Basic Auth where the API key is the
    username and the password is left blank. requests handles this
    via the `auth` parameter.
    """
    response = requests.get(
        SEARCH_URL,
        params={"q": name, "items_per_page": items_per_page},
        auth=(API_KEY, ""),
    )

    # Fail loudly and clearly rather than silently returning bad data
    if response.status_code != 200:
        raise RuntimeError(
            f"Request failed with status {response.status_code}: {response.text}"
        )

    return response.json()


if __name__ == "__main__":
    test_name = "Wilko"
    print(f"Searching Companies House for: '{test_name}'\n")

    results = search_company(test_name)

    print(f"Total results found: {results.get('total_results')}\n")

    for item in results.get("items", []):
        print(f"Name:           {item.get('title')}")
        print(f"Company number: {item.get('company_number')}")
        print(f"Status:         {item.get('company_status')}")
        print(f"Address:        {item.get('address_snippet')}")
        print("-" * 50)
