# READ THE FRIDGE PRODUCT DATASET (data/fridge_products/annotations.csv, built by prepare_data.py)
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from utilities.model import IMAGE_SIZE, MEAN, STD, SquarePad
from utilities.preprocessing import PrepareViTImage


def read_annotations(path, split=None):
    """Rows of annotations.csv, optionally one split ("train" or "test")."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if split is None or row["split"] == split]
    if not rows:
        raise ValueError(f"No images in {path} for split {split}.")
    return rows


class FridgeDataset(Dataset):
    """Images and their category index. Paths in annotations.csv are relative to the GD_vision folder."""

    def __init__(self, rows, classes, root, transform):
        index = {name: i for i, name in enumerate(classes)}
        self.samples = [(Path(root) / row["image"], index[row["category"]]) for row in rows]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def balanced_weights(rows, real_weight):
    """Lika stor chans för varje kategori. Inom kategorin väger riktiga kylkamerautklipp mer än katalogbilder."""
    factor = [real_weight if row["source"] == "real" else 1.0 for row in rows]
    totals = Counter()
    for row, weight in zip(rows, factor):
        totals[row["category"]] += weight
    return [weight / totals[row["category"]] for row, weight in zip(rows, factor)]


class MotionBlur:
    """Rörelseoskärpa i slumpad riktning, som när produkten rör sig framför kameran."""

    def __call__(self, image):
        if random.random() > 0.35:
            return image
        length = random.choice([3, 5, 7, 9, 13])
        kernel = np.zeros((length, length), np.float32)
        angle = np.radians(random.uniform(0, 180))
        center = (length - 1) / 2
        for t in np.linspace(-center, center, length * 2):
            kernel[int(round(center + t * np.sin(angle))), int(round(center + t * np.cos(angle)))] = 1
        # Pillow klarar bara 3x3- och 5x5-kärnor, så OpenCV gör filtreringen.
        return Image.fromarray(cv2.filter2D(np.asarray(image), -1, kernel / kernel.sum()))


class LowResolution:
    """Små produkter långt bort: skala ner och upp igen."""

    def __call__(self, image):
        if random.random() > 0.3:
            return image
        factor = random.uniform(0.25, 0.6)
        small = image.resize((max(8, int(image.width * factor)), max(8, int(image.height * factor))), Image.BILINEAR)
        return small.resize(image.size, Image.BILINEAR)


def training_transform():
    """Samma förberedelse som på Pi:n (PrepareViTImage + kvadrat) plus kameraeffekter och slumpad beskärning."""
    return transforms.Compose([
        PrepareViTImage(), MotionBlur(), LowResolution(), SquarePad(),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.55, 1.0), ratio=(0.75, 1.33), interpolation=InterpolationMode.BILINEAR),
        transforms.RandomRotation(15, fill=127),
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.3, hue=0.03),
        transforms.RandomGrayscale(0.05),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
    ])
