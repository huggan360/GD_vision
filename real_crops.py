"""Riktiga produktutklipp från kylkameran, märkta med kategori: python real_crops.py

Två källor:
  Pi-inspelningar: spåren som GD_tracking/mine_recordings.py hittade (nummer från granskningsarken label_*.jpg).
                   Inspelningarna som YOLO använder som videovalidering (var sjunde) blir test här också.
  Foton 24 nov:    rutorna i yolo_dataset.zip i tidsordning. Bara träning (andra tillfällen än Pi-inspelningarna).
Utklippen görs som på Pi:n: exakt YOLO-rutan ur bilden utan de högra 450 px, högst 512 px. Bara tydliga produkter är märkta.
"""

import csv
import json
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from utilities.taxonomy import NAMES

ROOT = Path(__file__).resolve().parent

# Settings
TRACKING = ROOT.parent / "GD_tracking"
MINING = TRACKING / "data/mining"
RECORDINGS = TRACKING / "data/pi_recordings"
ARCHIVE = ROOT.parent / "yolo_dataset.zip"
OUTPUT = ROOT / "data/fridge_products/real"
IGNORE_RIGHT_PIXELS = 450  # Samma som GD_software/src/program.hpp.
MINING_SCALE = 2304 / 1024  # Granskningsbilderna är nerskalade till 1024 px höjd.
TEST_EVERY = 7  # Samma inspelningar som YOLO:s videovalidering.


def numbers(*parts):
    result = []
    for part in parts:
        result += list(range(part[0], part[1] + 1)) if isinstance(part, tuple) else [part]
    return result


# Spårnummer från Pi-inspelningarna.
TRACK_LABELS = {
    "Milk": [48, 54, 55, 475, 477, 478, 479, 674, 675, 676, 677, 678, 679, 686, 687, 688, 724],
    "Sour cream (gräddfil)": [446, 461, 466],
    "Whipping cream": [697, 700, 701, 702],  # Sprejgrädde.
    "Hard cheese": [332, 333, 334, 337, 346, 363, 364, 365, 615],
    "Butter": [336, 348, 470],  # Bregott.
    "Margarine & spread": [511],
    "Eggs": [593],
    "Juice (other)": [77, 282, 520],  # Tropisk Fontän.
    "Soda": [480, 481, 482, 503, 517],  # Zeroh m.fl.
    "Energy drink": [569, 570],  # Red Bull.
    "Beer": [87, 88, 89, 91, 92, 95, 118, 122, 123, 124, 129, 133, 134, 136, 138, 152, 154, 434, 435, 495, 497, 504],
    "Wine": [522],
    "Asian sauce": [1, 450, 456],  # Hoisin.
    "Ketchup": [469],
    "Leftovers container": [75, 76, 79, 193, 194, 195, 204, 215, 274, 329, 330, 636, 644, 738, 740],
    "Not a fridge item": [84, 350, 357, 524],  # Rostad lök, salt, chips.
}

# Rutnummer bland fotona i yolo_dataset.zip (i tidsordning).
PHOTO_LABELS = {
    "Sour milk (filmjölk)": numbers(0, (8, 15)),  # Arla Mellanfil.
    "Soda": numbers(1, (144, 147), 246, 247, 252, 253, (256, 258)),  # Zeroh, läskflaska, läskburkar.
    "Energy drink": numbers((248, 251)),  # Red Bull.
    "Hard cheese": numbers(17, (34, 39), (193, 202), 243, 245),
    "Tofu": numbers(18, 19, 204, (218, 221)),
    "Cooking cream": numbers((20, 25)),  # Matlagningsgrädde.
    "Sour cream (gräddfil)": numbers((126, 133)),
    "Juice (other)": numbers(26, 27, 28, 30, 31, 32),  # Tropisk Fontän.
    "Beer": numbers((40, 46), 116, 117, 118, 119, (123, 125), (228, 236), (379, 382)),
    "Onion": numbers((47, 54), (56, 60), (215, 217)),
    "Bell pepper": numbers((154, 160)),
    "Zucchini": numbers((161, 166)),
    "Fresh herbs": numbers((181, 185)),  # Persilja.
    "Lemon": numbers((186, 192)),
    "Chicken": numbers(150),  # Kronfågel.
    "Ketchup": numbers((67, 76), (95, 98)),  # Felix.
    "Eggs": numbers((77, 88)),
    "Butter": numbers((112, 115), (222, 227)),  # Svenskt smör, Bregott.
    "Peanut butter": numbers((108, 111)),
    "Milk": numbers((136, 140), 148, 149, 205, 207, 208, 210, 211, 240, 242),  # Laktosfri mellanmjölk.
    "Mustard": numbers((331, 334), (338, 340), 377, 378),  # Dijon, Skånsk senap.
    "Soy sauce": numbers((324, 330)),
    "Pesto": numbers((341, 345)),
    "Caviar spread": numbers((361, 367)),  # Kalles.
    "Not a fridge item": numbers(254, 255, (264, 269), (284, 287)),  # Salt, olja, flingsalt.
}


def save(crop, target):
    if min(crop.shape[:2]) < 32:  # Pi:n hoppar också över utklipp under 32 px.
        return False
    scale = min(1.0, 512 / max(crop.shape[:2]))
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    target.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])


def track_crops(rows):
    data = json.loads((MINING / "tracks.json").read_text())
    by_id = {t["id"]: t for t in data["tracks"]}
    videos = sorted({t["video"] for t in data["tracks"]})
    test_videos = set(videos[3::TEST_EVERY])
    for category, ids in TRACK_LABELS.items():
        for track_id in ids:
            track = by_id[track_id]
            split = "test" if track["video"] in test_videos else "train"
            frames = data["detections"][track["video"]]["frames"]
            video = cv2.VideoCapture(str(RECORDINGS / f"{track['video']}.mp4"))
            for number in track["picks"]:
                box = next(d["box"] for d in frames[str(number)] if d["track"] == track["track"])
                video.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, frame = video.read()
                if not ok:
                    continue
                frame = frame[:, :frame.shape[1] - IGNORE_RIGHT_PIXELS]
                x1, y1, x2, y2 = (int(round(v * MINING_SCALE)) for v in box)
                name = f"{split}/{category}/pi_{track['video']}_{track_id}_{number:05d}.jpg"
                if save(frame[max(0, y1):y2, max(0, x1):x2], OUTPUT / name):
                    rows.append({"image": f"real/{name}", "category": category, "split": split, "source": "pi_recording", "group": f"{track['video']}_{track_id}"})


def photo_crops(rows):
    # Samma ordning som när rutorna numrerades: foton i tidsordning, rutorna i labelfilens ordning.
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        taken = {Path(r["image"]).stem: r["source_image"] for r in csv.DictReader(archive.read(next(n for n in names if n.endswith("annotations.csv"))).decode().splitlines())}
        photos = sorted((datetime.strptime(taken[Path(n).stem][6:21], "%Y%m%d-%H%M%S"), Path(n).stem, n) for n in names if "/images/" in n and n.endswith(".jpg"))
        boxes = []
        for _, stem, name in photos:
            for line in archive.read(name.replace("/images/", "/labels/")[:-4] + ".txt").decode().splitlines():
                if line.split():
                    boxes.append((name, [float(v) for v in line.split()[1:]]))
        label_of = {number: category for category, chosen in PHOTO_LABELS.items() for number in chosen}
        for number, (name, (x, y, w, h)) in enumerate(boxes):
            if number not in label_of:
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            full_width = image.shape[1]
            image = image[:, :full_width - IGNORE_RIGHT_PIXELS]
            left, right = int((x - w / 2) * full_width), min(int((x + w / 2) * full_width), image.shape[1])
            top, bottom = int((y - h / 2) * image.shape[0]), int((y + h / 2) * image.shape[0])
            category = label_of[number]
            target = f"train/{category}/photo_{number:03d}.jpg"
            if save(image[max(0, top):bottom, max(0, left):right], OUTPUT / target):
                rows.append({"image": f"real/{target}", "category": category, "split": "train", "source": "photo", "group": Path(name).stem})


if __name__ == "__main__":
    assert all(c in NAMES for c in list(TRACK_LABELS) + list(PHOTO_LABELS)), "Okänd kategori"
    rows = []
    track_crops(rows)
    photo_crops(rows)
    with (OUTPUT.parent / "real_crops.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "test"):
        counts = Counter(r["category"] for r in rows if r["split"] == split)
        print(f"{split}: {sum(counts.values())} utklipp i {len(counts)} kategorier", dict(counts))
