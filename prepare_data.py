"""Bygg ViT-datasetet för kylvarornas kategorier: python prepare_data.py

Kör först collect_ica.py (+ --images), collect_off.py och real_crops.py. Skriptet
1. samlar alla bilder och ger dem en kategori från utilities/taxonomy.py,
2. gör kylkamerautklipp av katalogbilderna (produkten i ett riktigt kylfoto, klippt som på Pi:n),
3. skriver data/fridge_products/annotations.csv med bild, kategori, grupp, källa och split.
Test = riktiga utklipp från Pi-inspelningar som ingen modell tränar på. Allt annat är träning.
"""

import csv
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from utilities.fridge_crops import cut_out_product, make_crop, read_real_photos
from utilities.taxonomy import GROUP, NAMES, OFF_TO_CATEGORY, category_for, grocerystore_category

ROOT = Path(__file__).resolve().parent

# Settings
DATA = ROOT / "data/fridge_products"
COMPLETE = ROOT / "data/complete_dataset"  # De tidigare bilderna (ICA, Open Food Facts, GroceryStore-ikoner).
GROCERYSTORE = ROOT / "data/sources/grocerystore/dataset"  # git clone https://github.com/marcusklasson/GroceryStoreDataset
ARCHIVE = ROOT.parent / "yolo_dataset.zip"  # Riktiga kylfoton att klistra in produkterna i.
CROPS_PER_IMAGE = 2
BACKGROUND_HEIGHT = 1536  # Kylfotona i 1536 px höjd: produkterna blir ungefär lika stora som Pi:ns utklipp.
WORKERS = 8
SEED = 7


def relative(path):
    return str(Path(path).relative_to(ROOT))


def collect():
    rows = []
    # ICA:s katalog (collect_ica.py).
    ica_ids = set()
    for line in (DATA / "ica_products.jsonl").open(encoding="utf-8"):
        product = json.loads(line)
        path = DATA / "images/ica" / f"{product['id']}.jpg"
        category = category_for(product["ica_category"], product["name"])
        if category and path.exists():
            ica_ids.add(product["id"])
            rows.append({"image": relative(path), "category": category, "source": "ica", "product": product["name"], "split": "train"})
    # complete_dataset: ICA-produkter som inte redan finns ovan, Open Food Facts och GroceryStore-ikoner.
    for row in csv.DictReader((COMPLETE / "annotations.csv").open(encoding="utf-8")):
        if row["source"] == "ica":
            if row["product_id"] in ica_ids:
                continue
            original = json.loads(row["categories_original"] or "[]")
            category = category_for(original[0] if original else "", row["product_name"]) or category_for(row["category"], row["product_name"])
        else:
            category = category_for(row["category"], row["product_name"])
        if category:
            rows.append({"image": relative(COMPLETE / row["image"]), "category": category, "source": f"complete_{row['source']}", "product": row["product_name"], "split": "train"})
    # Open Food Facts (collect_off.py).
    for row in csv.DictReader((DATA / "off_products.csv").open(encoding="utf-8")):
        path = DATA / "images/off" / f"{row['code']}.jpg"
        if row["off_category"] in OFF_TO_CATEGORY and path.exists():
            rows.append({"image": relative(path), "category": OFF_TO_CATEGORY[row["off_category"]], "source": "off", "product": row["name"], "split": "train"})
    # GroceryStore: naturliga foton från en svensk butik.
    for path in sorted(GROCERYSTORE.glob("*/*/*/**/*.jpg")):
        category = grocerystore_category(path.relative_to(GROCERYSTORE))
        if category:
            rows.append({"image": relative(path), "category": category, "source": "grocerystore", "product": path.parent.name, "split": "train"})
    # Riktiga utklipp från kylkameran (real_crops.py).
    for row in csv.DictReader((DATA / "real_crops.csv").open(encoding="utf-8")):
        rows.append({"image": relative(DATA / row["image"]), "category": row["category"], "source": "real", "product": row["group"], "split": row["split"]})
    return rows


def make_crops(rows):
    cv2.setNumThreads(1)
    backgrounds = read_real_photos(ARCHIVE, BACKGROUND_HEIGHT, 450)[::2]  # Varannan bild räcker som bakgrund och sparar minne.
    catalog = [row for row in rows if row["source"] in ("ica", "off") or row["source"].startswith("complete_")]

    def one(task):
        row, number = task
        target = DATA / "crops" / row["category"] / f"{Path(row['image']).stem}_{row['source']}_{number}.jpg"
        if not target.exists():
            rng = random.Random(f"{SEED}-{row['image']}-{number}")
            try:
                color, alpha = cut_out_product(ROOT / row["image"])
            except Exception:
                return None
            crop = make_crop(color, alpha, rng.choice(backgrounds), rng)
            if crop is None:
                return None
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
        return {"image": relative(target), "category": row["category"], "source": "fridge_crop", "product": row["product"], "split": "train"}

    tasks = [(row, number) for row in catalog for number in range(CROPS_PER_IMAGE)]
    print(f"{len(tasks)} kylkamerautklipp (befintliga hoppas över)", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return [row for row in pool.map(one, tasks) if row]


if __name__ == "__main__":
    rows = collect()
    rows += make_crops(rows)
    assert all(row["category"] in NAMES for row in rows)
    for row in rows:
        row["group"] = GROUP[row["category"]]
    with (DATA / "annotations.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "category", "group", "source", "product", "split"])
        writer.writeheader()
        writer.writerows(rows)
    (DATA / "classes.json").write_text(json.dumps(NAMES, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = Counter(row["category"] for row in rows if row["split"] == "train" and row["source"] != "fridge_crop")
    sources = Counter(row["source"] for row in rows)
    print(f"{len(rows)} bilder: {dict(sources)}")
    print(f"{len(NAMES)} kategorier. Färst bilder (utan kylkamerautklipp):", sorted(counts.items(), key=lambda item: item[1])[:15])
    print(f"Dataset: {DATA / 'annotations.csv'}")
