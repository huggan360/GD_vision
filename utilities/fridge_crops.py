"""Kylkamerautklipp av produktbilder: produkten klistras in i ett riktigt kylfoto och klipps sedan ut som på Pi:n.

Funktionerna kommer från GD_tracking (utilities/synthetic_data.py och utilities/mixed_data.py) men finns här så att
GD_vision inte behöver importera från GD_tracking. Skillnader mot YOLO-datan: fingrar i produktens storlek i stället för
en hel arm, och mildare oskärpa (Pi:n skickar spårets skarpaste bild till ViT).
"""

import csv
import random
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def cut_out_product(path):
    with Image.open(path) as source:
        image = np.array(ImageOps.exif_transpose(source).convert("RGBA"))
    image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    scale = min(1, 512 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    color = image[:, :, :3]
    white = ((color.min(axis=2) > 240) & (color.max(axis=2) - color.min(axis=2) < 20)).astype(np.uint8)
    _, regions = cv2.connectedComponents(white)
    edge_regions = np.unique(np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1])))
    background = (white != 0) & np.isin(regions, edge_regions)
    alpha = image[:, :, 3].astype(np.float32) / 255
    masked_alpha = alpha * ~background
    if np.count_nonzero(masked_alpha) > 0.02 * masked_alpha.size:
        alpha = cv2.GaussianBlur(masked_alpha, (3, 3), 0.5)
    y, x = np.where(alpha > 0.05)
    if len(x) == 0:
        raise ValueError(f"Produkten har inga synliga pixlar: {path}")
    return color[y.min():y.max() + 1, x.min():x.max() + 1], alpha[y.min():y.max() + 1, x.min():x.max() + 1]


def read_real_photos(archive, image_height, ignore_right):
    photos = []
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
        sources = {}
        csv_name = next(name for name in names if name.endswith("annotations.csv"))
        for row in csv.DictReader(source.read(csv_name).decode().splitlines()):
            sources[Path(row["image"]).stem] = row["source_image"]
        for name in sorted(name for name in names if "/images/" in name and name.endswith(".jpg")):
            stem = Path(name).stem
            label = name.replace("/images/", "/labels/")[:-4] + ".txt"
            if label not in names or stem not in sources:
                raise ValueError(f"Saknar label eller CSV-rad för {name}")
            image = cv2.imdecode(np.frombuffer(source.read(name), np.uint8), cv2.IMREAD_COLOR)
            full_width = image.shape[1]
            if full_width <= ignore_right:
                raise ValueError(f"{name} är bara {full_width} pixlar bred.")
            image = image[:, :full_width - ignore_right]
            boxes = []
            for line in source.read(label).decode().splitlines():
                values = line.split()
                if not values:
                    continue
                box = [float(value) for value in values[1:]]
                if len(box) != 4 or not all(0 <= value <= 1 for value in box):
                    raise ValueError(f"Konstig rad i {label}: {line}")
                # Klipp rutan vid snittet. En smal rest av en produkt räknas inte.
                x, y, w, h = box
                left, right = (x - w / 2) * full_width, min((x + w / 2) * full_width, image.shape[1])
                if right - left < max(8, 0.3 * w * full_width):
                    continue
                boxes.append([(left + right) / 2 / image.shape[1], y, (right - left) / image.shape[1], h])
            if image.shape[0] != image_height:
                image = cv2.resize(image, (round(image.shape[1] * image_height / image.shape[0]), image_height), interpolation=cv2.INTER_AREA)
            # Filnamnet photo-20261124-130603.jpg ger tiden då fotot togs.
            taken = datetime.strptime(sources[stem][6:21], "%Y%m%d-%H%M%S")
            photos.append({"stem": stem, "source_image": sources[stem], "taken": taken, "image": image, "boxes": boxes})
    return sorted(photos, key=lambda photo: (photo["taken"], photo["stem"]))


def match_light(color, background, rng):
    tone = background.reshape(-1, 3).mean(axis=0)
    tint = (tone / max(1.0, tone.mean())) ** rng.uniform(0.2, 0.8)
    gain = rng.uniform(0.5, 1.2) * np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    color = color.astype(np.float32) * tint * gain
    # Ljuset faller ojämnt över produkten.
    height, width = color.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.indices((height, width), dtype=np.float32)
    ramp = (xx / max(1, width - 1) - 0.5) * np.cos(angle) + (yy / max(1, height - 1) - 0.5) * np.sin(angle)
    color *= (1 + ramp * rng.uniform(0, 0.5))[:, :, None]
    return np.clip(color, 0, 255)


def transform_product(color, alpha, background, rng):
    color = match_light(color, background, rng)
    layer = np.dstack((color * alpha[:, :, None], alpha)).astype(np.float32)
    height, width = alpha.shape
    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    tilt = rng.choice([0.0, 0.08, 0.18, 0.25])
    destination = source + np.float32([[rng.uniform(-tilt, tilt) * width, rng.uniform(-tilt, tilt) * height] for _ in range(4)])
    angle = rng.uniform(-15, 15) if rng.random() < 0.5 else rng.uniform(-90, 90)
    destination = cv2.transform(destination[None], cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1))[0]
    destination -= destination.min(axis=0) - 8
    size = np.ceil(destination.max(axis=0) + 9).astype(int)
    layer = cv2.warpPerspective(layer, cv2.getPerspectiveTransform(source, destination.astype(np.float32)), tuple(int(value) for value in size))
    background_height, background_width = background.shape[:2]
    if rng.random() < 0.15:
        target_width, target_height = rng.uniform(0.09, 0.23) * background_width, rng.uniform(0.04, 0.10) * background_height
    else:
        target_width, target_height = rng.uniform(0.18, 0.75) * background_width, rng.uniform(0.08, 0.32) * background_height
    scale = min(target_width / layer.shape[1], target_height / layer.shape[0])
    size = (max(6, round(layer.shape[1] * scale)), max(6, round(layer.shape[0] * scale)))
    layer = cv2.resize(layer, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return blur_layer(layer, rng)


def choose_position(layer, image, rng):
    height, width = layer.shape[:2]
    image_height, image_width = image.shape[:2]
    if rng.random() < 0.65:
        x, y = rng.uniform(0.15, 0.80) * image_width, rng.uniform(0.20, 0.75) * image_height
    else:
        x, y = rng.uniform(0, 1) * image_width, rng.uniform(0, 1) * image_height
    x, y = round(x - width / 2), round(y - height / 2)
    if rng.random() < 0.9:
        x, y = min(max(0, x), image_width - width), min(max(0, y), image_height - height)
    return x, y


def paste_layer(image, layer, x, y):
    height, width = layer.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(image.shape[1], x + width), min(image.shape[0], y + height)
    if right - left < 6 or bottom - top < 6:
        return None
    visible = layer[top - y:bottom - y, left - x:right - x]
    opacity = np.clip(visible[:, :, 3:4], 0, 1)
    py, px = np.where(opacity[:, :, 0] > 0.05)
    if len(px) < 0.15 * opacity.size or px.max() - px.min() < 6 or py.max() - py.min() < 6:
        return None
    area = image[top:bottom, left:right]
    area[:] = np.clip(visible[:, :, :3] + area * (1 - opacity), 0, 255).astype(np.uint8)
    return left + int(px.min()), top + int(py.min()), left + int(px.max()) + 1, top + int(py.max()) + 1


def vary_background(background, boxes, rng):
    height, width = background.shape[:2]
    zoom = rng.uniform(1.0, 1.25)
    matrix = cv2.getRotationMatrix2D((width / 2 + rng.uniform(-0.05, 0.05) * width, height / 2 + rng.uniform(-0.05, 0.05) * height), rng.uniform(-3, 3), zoom)
    image = cv2.warpAffine(background, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    moved = []
    for x, y, w, h in boxes:
        corners = np.float32([[(x - w / 2) * width, (y - h / 2) * height], [(x + w / 2) * width, (y - h / 2) * height], [(x + w / 2) * width, (y + h / 2) * height], [(x - w / 2) * width, (y + h / 2) * height]])
        corners = cv2.transform(corners[None], matrix)[0]
        left, top = corners.min(axis=0)
        right, bottom = corners.max(axis=0)
        clipped = (max(0.0, left), max(0.0, top), min(float(width), right), min(float(height), bottom))
        if clipped[2] - clipped[0] > 6 and clipped[3] - clipped[1] > 6 and (clipped[2] - clipped[0]) * (clipped[3] - clipped[1]) > 0.3 * (right - left) * (bottom - top):
            moved.append(clipped)
        elif clipped[2] > clipped[0] and clipped[3] > clipped[1]:
            moved.append(None)  # En bit produkt syns men räknas inte. Bilden används ändå, men den biten skyddas inte.
    return image, [box for box in moved if box is not None]


def finish_image(image, rng):
    image = image.astype(np.float32)
    image *= np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    contrast = rng.uniform(0.7, 1.2)
    image = (image - 128) * contrast + 128 + rng.uniform(-30, 25)
    image = 255 * (np.clip(image, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.4:
        image += np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2, 8), image.shape[:2])[:, :, None]
    image = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.4, 1.2))
    return image


# Fingrar i produktens storlek från en kant. YOLO-datans arm är gjord för hela bilden och täcker för mycket av ett utklipp.
def add_fingers(image, box, rng):
    left, top, right, bottom = (int(v) for v in box)
    width, height = right - left, bottom - top
    side = rng.choice(["left", "right", "bottom", "left", "right"])
    thickness = max(3, int(min(width, height) * rng.uniform(0.09, 0.15)))
    length = rng.uniform(0.2, 0.4) * (width if side != "bottom" else height)
    count = rng.choice([2, 3, 4])
    mask = np.zeros(image.shape[:2], np.uint8)
    for i in range(count):
        if side == "bottom":
            x = left + width * (0.25 + 0.5 * (i + rng.uniform(0.2, 0.8)) / count)
            start, end = (x, bottom + thickness), (x + rng.uniform(-0.2, 0.2) * thickness, bottom - length)
        else:
            y = top + height * (0.3 + 0.5 * (i + rng.uniform(0.2, 0.8)) / count)
            edge, inward = (left - thickness, 1) if side == "left" else (right + thickness, -1)
            start, end = (edge, y), (edge + inward * length, y + rng.uniform(-0.3, 0.3) * thickness)
        cv2.line(mask, tuple(int(v) for v in start), tuple(int(v) for v in end), 255, thickness, cv2.LINE_AA)
        cv2.circle(mask, tuple(int(v) for v in end), thickness // 2, 255, -1, cv2.LINE_AA)  # Rundad fingertopp.
    skin = np.float32(rng.choice([(95, 135, 180), (125, 165, 205), (145, 185, 225), (65, 95, 140), (80, 120, 170), (110, 140, 175)]))
    tone = image.reshape(-1, 3).mean(axis=0)
    skin *= rng.uniform(0.7, 1.1) * (tone / max(1.0, tone.mean())) ** 0.5
    shade = cv2.GaussianBlur(np.random.default_rng(rng.getrandbits(32)).normal(1, 0.08, image.shape[:2]).astype(np.float32), (0, 0), 3)
    color = np.clip(skin[None, None] * shade[:, :, None], 0, 255)
    opacity = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), rng.uniform(0.8, 2.0))[:, :, None]
    image[:] = np.clip(color * opacity + image * (1 - opacity), 0, 255).astype(np.uint8)


# Mildare oskärpa än i YOLO-datan: Pi:n skickar spårets skarpaste bild till ViT, så etiketten ska oftast gå att läsa.
def blur_layer(layer, rng):
    layer = cv2.copyMakeBorder(layer, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=0)
    if rng.random() < 0.35:
        length = rng.choice([3, 5, 7, 9])
        angle = np.radians(rng.uniform(0, 180))
        kernel = np.zeros((length, length), np.float32)
        center = (length - 1) / 2
        dx, dy = np.cos(angle) * center, np.sin(angle) * center
        cv2.line(kernel, (round(center - dx), round(center - dy)), (round(center + dx), round(center + dy)), 1, 1)
        layer = cv2.filter2D(layer, -1, kernel / kernel.sum(), borderType=cv2.BORDER_CONSTANT)
    if rng.random() < 0.2:
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.4, 1.2), borderType=cv2.BORDER_CONSTANT)
    return layer


# Ett utklipp: produkten i ett slumpat kylfoto, fingrar på en kant ibland, rutan något fel placerad (som YOLO-rutan).
def make_crop(color, alpha, background, rng):
    image, _ = vary_background(background["image"], background["boxes"], rng)
    layer = transform_product(color, alpha, image, rng)
    x, y = choose_position(layer, image, rng)
    box = paste_layer(image, layer, x, y)
    if box is None:
        return None
    if rng.random() < 0.6:
        add_fingers(image, box, rng)
    image = finish_image(image, rng)
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    # YOLO-rutan sitter sällan exakt: varje kant flyttas -8 % till +12 %.
    left, right = left - rng.uniform(-0.08, 0.12) * width, right + rng.uniform(-0.08, 0.12) * width
    top, bottom = top - rng.uniform(-0.08, 0.12) * height, bottom + rng.uniform(-0.08, 0.12) * height
    crop = image[max(0, int(top)):int(bottom), max(0, int(left)):int(right)]
    if min(crop.shape[:2]) < 32:
        return None
    scale = min(1.0, 512 / max(crop.shape[:2]))  # Pi:n sparar högst 512 px.
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
