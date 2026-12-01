"""Hämta ICA:s publika kategorisidor och produktbilder för kylvaror: python collect_ica.py [--images]

Steg 1 (utan flagga): gå igenom kategorisidorna för kylrelevanta huvudkategorier och spara alla produkter
i data/fridge_products/ica_products.jsonl. Sidor som redan finns i swedish-grocery-dataset används direkt.
Steg 2 (--images): ladda ner bilder för produkter vars ICA-kategori finns i utilities/taxonomy.py.

Samma hänsyn som i swedish-grocery-dataset: robots.txt följs, minst 2 s mellan sidor, sidor sparas i cache
och hämtas aldrig två gånger. Bilderna är ICA:s (projektbruk, ingen öppen licens).
"""

import argparse
import io
import json
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup
from PIL import Image

ROOT = Path(__file__).resolve().parent

# Settings
OUTPUT = ROOT / "data/fridge_products"
OLD_CACHE = Path.home() / "Projects/swedish-grocery-dataset/data/raw/ica"  # Läses, skrivs aldrig.
CACHE = OUTPUT / "raw/ica_pages"
ORIGIN = "https://handla.ica.se"
AGENT = "GD-fridge-student-project/1.0"
DELAY = 2.0  # Sekunder mellan nya sidor.
MAX_PAGES = 400  # Säkerhetsgräns per huvudkategori.
IMAGE_SIZE = 800  # Längsta sida på sparade bilder.
ROOTS = {  # ICA:s huvudkategorier med kylvaror (godis, frys och bröd hoppas över).
    256: "Mejeri & ost",
    1: "Kött, chark & fågel",
    627: "Frukt & grönt",
    4942: "Fisk & skaldjur",
    208: "Färdigmat",
    2233: "Vegetariskt",
    306: "Dryck",
    939: "Skafferi",
}


def fetch(url, robots, retries=4):
    name = url.replace(ORIGIN + "/", "").strip("/").replace("/", "_") + ".html"
    for folder in (CACHE, OLD_CACHE):
        if (folder / name).exists():
            return (folder / name).read_text(encoding="utf-8"), True
    if not robots.can_fetch(AGENT, url):
        raise PermissionError(f"robots.txt tillåter inte {url}")
    for attempt in range(retries):
        time.sleep(DELAY)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=45) as response:
                text = response.read().decode("utf-8")
            CACHE.mkdir(parents=True, exist_ok=True)
            (CACHE / name).write_text(text, encoding="utf-8")
            return text, False
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(15 * (attempt + 1))  # Servern ber oss vänta: vänta allt längre.
        except (OSError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def collect_pages():
    robots = urllib.robotparser.RobotFileParser(ORIGIN + "/robots.txt")
    robots.read()
    products = {}
    for root, title in ROOTS.items():
        queue, seen, new = [f"{ORIGIN}/kategori/{root}"], set(), 0
        while queue and len(seen) < MAX_PAGES:
            url = queue.pop(0)
            if url in seen:
                continue
            seen.add(url)
            try:
                text, cached = fetch(url, robots)
            except Exception as error:
                print(f"  misslyckades: {url}: {error}", flush=True)
                continue
            new += not cached
            soup = BeautifulSoup(text, "html.parser")
            for card in soup.select('[itemtype="https://schema.org/Product"]'):
                link, image = card.select_one("a.product-link"), card.select_one('img[itemprop="image"]')
                if not link or not image or not link.get("href", "").startswith("/produkt/"):
                    continue
                key = link["href"].rsplit("/", 1)[-1]
                categories = json.loads(link.get("data-categories") or "[]")
                source = card.select_one("source[srcset]")
                image_url = source["srcset"].split(",")[0].split()[0] if source else image["src"]
                products.setdefault(key, {"id": key, "name": link.get("data-name") or image.get("alt", ""), "brand": link.get("data-brand", ""),
                                          "ica_category": categories[0] if categories else "", "categories": categories, "root": title,
                                          "image_url": image_url, "source_url": ORIGIN + link["href"]})
            for match in sorted(set(re.findall(rf'href="(/kategori/{root}/page/\d+)"', text))):
                if ORIGIN + match not in seen:
                    queue.append(ORIGIN + match)
        print(f"{title}: {len(seen)} sidor ({new} nya), {len(products)} produkter totalt", flush=True)
    with (OUTPUT / "ica_products.jsonl").open("w", encoding="utf-8") as file:
        for product in products.values():
            file.write(json.dumps(product, ensure_ascii=False) + "\n")


def download_images():
    from utilities.taxonomy import ICA_TO_CATEGORY

    products = [json.loads(line) for line in (OUTPUT / "ica_products.jsonl").open(encoding="utf-8")]
    wanted = [p for p in products if p["ica_category"] in ICA_TO_CATEGORY]
    old = Path.home() / "Projects/swedish-grocery-dataset/data/originals/ica"
    (OUTPUT / "images/ica").mkdir(parents=True, exist_ok=True)

    def one(product):
        target = OUTPUT / "images/ica" / f"{product['id']}.jpg"
        if target.exists():
            return True
        try:
            local = next(old.glob(f"ica_{product['id']}.*"), None)  # Redan nedladdad av swedish-grocery-dataset.
            if local:
                data = local.read_bytes()
            else:
                time.sleep(0.5)
                request = urllib.request.Request(product["image_url"], headers={"User-Agent": AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()
            image = Image.open(io.BytesIO(data)).convert("RGB")
            image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
            image.save(target, quality=92)
            return True
        except Exception as error:
            print(f"  bild misslyckades: {product['id']}: {error}", flush=True)
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        done = sum(pool.map(one, wanted))
    print(f"Bilder: {done} av {len(wanted)} kylprodukter i {OUTPUT / 'images/ica'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="Ladda ner bilder i stället för att hämta sidor.")
    download_images() if parser.parse_args().images else collect_pages()
