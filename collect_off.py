"""Hämta produktbilder från Open Food Facts för kategorierna i utilities/taxonomy.py: python collect_off.py

Varje kategori med Open Food Facts-kategorier fylls på (nordiska produkter först, sedan de mest skannade i världen).
Sökindexet search.openfoodfacts.org används (huvudsajtens sök-API svarar ofta 503). Bilderna har licensen CC BY-SA.
Bilder som redan finns hämtas aldrig igen.
"""

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from utilities.taxonomy import CATEGORIES

ROOT = Path(__file__).resolve().parent

# Settings
OUTPUT = ROOT / "data/fridge_products"
AGENT = "GD-fridge-student-project/1.0"
PER_TAG = 80  # Bilder per Open Food Facts-kategori.
LARGER = {"en:beers": 900, "en:wines": 350, "en:ciders": 250, "en:sodas": 300, "en:energy-drinks": 250, "en:milks": 300}  # Vanliga i vår kyl.
COUNTRIES = ["en:sweden", "en:finland", "en:norway", "en:denmark", None]
SEARCH_PAUSE = 3.0  # Sekunder mellan sökningar.


def search(tag, country, page):
    query = f'categories:"{tag}"' + (f' AND countries:"{country}"' if country else "")
    parameters = {"q": query, "fields": "code,product_name,brands,image_front_url", "page_size": 100, "page": page, "sort_by": "-unique_scans_n"}
    request = urllib.request.Request("https://search.openfoodfacts.org/search?" + urllib.parse.urlencode(parameters), headers={"User-Agent": AGENT})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response).get("hits", [])
        except (urllib.error.URLError, TimeoutError) as error:
            wait = 30 * (attempt + 1)  # Servern är belastad: vänta allt längre.
            print(f"  sökning misslyckades ({error}), väntar {wait} s", flush=True)
            time.sleep(wait)
    return []


def download(item):
    target = OUTPUT / "images/off" / f"{item['code']}.jpg"
    if target.exists():
        return item
    try:
        request = urllib.request.Request(item["url"], headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            target.write_bytes(response.read())
        return item
    except Exception as error:  # En trasig bild ska inte stoppa resten.
        print(f"  bild misslyckades: {item['code']}: {error}", flush=True)
        return None


if __name__ == "__main__":
    (OUTPUT / "images/off").mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / "off_products.csv"
    known = {row["code"]: row for row in csv.DictReader(manifest.open(encoding="utf-8"))} if manifest.exists() else {}
    for category, _, _, _, tags in CATEGORIES:
        for tag in tags:
            wanted = LARGER.get(tag, PER_TAG)
            have = sum(row["off_category"] == tag for row in known.values())
            chosen = []
            for country in COUNTRIES:
                page = 1
                while have + len(chosen) < wanted:
                    hits = search(tag, country, page)
                    time.sleep(SEARCH_PAUSE)
                    for hit in hits:
                        if have + len(chosen) >= wanted:
                            break
                        if hit.get("code") and hit.get("image_front_url") and hit["code"] not in known and all(c["code"] != hit["code"] for c in chosen):
                            chosen.append({"code": hit["code"], "name": hit.get("product_name", ""), "brand": hit.get("brands", ""), "off_category": tag,
                                           "country": country or "world", "url": hit["image_front_url"]})
                    if len(hits) < 100:
                        break
                    page += 1
                if have + len(chosen) >= wanted:
                    break
            with ThreadPoolExecutor(max_workers=4) as pool:
                for item in pool.map(download, chosen):
                    if item:
                        known[item["code"]] = item
            print(f"{category} ({tag}): {have} fanns, {len(chosen)} nya", flush=True)
            with manifest.open("w", newline="", encoding="utf-8") as file:  # Spara efter varje kategori, så att avbrott inte förlorar något.
                writer = csv.DictWriter(file, fieldnames=["code", "name", "brand", "off_category", "country", "url", "license"])
                writer.writeheader()
                writer.writerows(dict(row, license="CC BY-SA, Open Food Facts") for row in known.values())
    print(f"Klart: {len(known)} bilder i {OUTPUT / 'images/off'}")
