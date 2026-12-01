"""Steg 1 av 2 för Hailo-8: exportera Next-ViT till ONNX och förbered bilderna. Körs med träningsmiljön:
    ~/Projects/GD/GD_tracking/.venv/bin/python compile/onnx_next.py
Sedan steg 2 med Hailos miljö: compile/hailo_next.py.

ONNX-modellen får redan förberedda bilder (224x224, samma som image_transform) och ger två utgångar:
kategoripoäng (logits) och bildens embedding (features, före sista lagret) som minnet i GD_software använder.
Kalibreringsbilderna (riktiga kylutklipp + kylbilder) och testutklippen sparas som uint8 RGB i build/.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import timm.layers
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utilities.data import read_annotations  # noqa: E402
from utilities.model import IMAGE_SIZE, SquarePad, load_classifier  # noqa: E402
from utilities.preprocessing import PrepareViTImage  # noqa: E402
from utilities.taxonomy import GROUP  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/fridge-categories-nextvit/last.pth"
DATA = ROOT / "data/fridge_products/annotations.csv"
BUILD = ROOT / "compile/build"
CALIBRATION_IMAGES = 1024
SEED = 42


class Features(nn.Module):
    """Next-ViT -> (kategoripoäng, embedding). Normaliseringen till längd 1 görs utanför Hailo."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        features = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
        return self.model.get_classifier()(features), features


# Samma förberedelse som image_transform men utan normalisering: Hailo får uint8 RGB och normaliserar själv.
prepare = transforms.Compose([PrepareViTImage(), SquarePad(), transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BILINEAR)])


def pixels(rows):
    return np.stack([np.asarray(prepare(Image.open(ROOT / row["image"]).convert("RGB")), dtype=np.uint8) for row in rows])


if __name__ == "__main__":
    BUILD.mkdir(parents=True, exist_ok=True)
    timm.layers.set_fused_attn(False)  # Vanlig MatMul + Softmax i stället för en sammanslagen operation som Hailo inte läser.
    model, classes = load_classifier(CHECKPOINT, torch.device("cpu"))
    onnx = BUILD / "nextvit_small.onnx"
    torch.onnx.export(Features(model).eval(), torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE), str(onnx), opset_version=13,
                      input_names=["images"], output_names=["logits", "features"], dynamo=False)

    # Kalibrering: alla riktiga kylutklipp från träningen, resten kylbilder.
    train = read_annotations(DATA, "train")
    real = [row for row in train if row["source"] == "real"]
    fridge = [row for row in train if row["source"] == "fridge_crop"]
    chosen = real[:CALIBRATION_IMAGES] + random.Random(SEED).sample(fridge, max(0, CALIBRATION_IMAGES - len(real)))
    np.save(BUILD / "calibration.npy", pixels(chosen))

    # Testutklippen från Pi-inspelningar, samma som evaluate.py.
    test = read_annotations(DATA, "test")
    np.save(BUILD / "test.npy", pixels(test))
    (BUILD / "test.json").write_text(json.dumps({"truth": [classes.index(row["category"]) for row in test],
                                                 "class_groups": [GROUP[name] for name in classes]}))
    # Klassnamnen i modellens ordning, en per rad. Kopieras till GD_software/vit/classes.txt tillsammans med HEF-filen.
    (CHECKPOINT.parent / "classes.txt").write_text("\n".join(classes) + "\n")
    print(onnx, f"{len(chosen)} kalibreringsbilder, {len(test)} testutklipp")
