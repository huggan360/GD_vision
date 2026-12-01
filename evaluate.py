"""Edit the settings below, then run: python evaluate.py

Testar på riktiga kylkamerautklipp från Pi-inspelningar som ingen modell tränat på (split "test" i annotations.csv).
Mäter rätt kategori, rätt grupp (t.ex. Sauces), topp 3, och per spår med den skarpaste bilden, som Pi:n gör.
"""

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from PIL import Image

from utilities.data import read_annotations
from utilities.devices import choose_device
from utilities.files import write_json
from utilities.metrics import classification_metrics
from utilities.model import image_transform, load_classifier
from utilities.taxonomy import GROUP

ROOT = Path(__file__).resolve().parent

# Settings
DATA = ROOT / "data/fridge_products/annotations.csv"
CHECKPOINT = ROOT / "models/fridge-categories/last.pth"
DEVICE = "auto"


@torch.inference_mode()
def evaluate(checkpoint=CHECKPOINT, device=None, quiet=False):
    device = device or choose_device(DEVICE)
    model, classes = load_classifier(checkpoint, device)
    model.eval()
    transform = image_transform()
    rows = read_annotations(DATA, "test")
    confusion = torch.zeros((len(classes), len(classes)), dtype=torch.long)
    right = top3 = group_right = 0
    tracks = defaultdict(list)  # Spår -> [(skärpa, rätt?)]
    wrong = Counter()
    for row in rows:
        path = ROOT / row["image"]
        probabilities = model(transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)).softmax(1)[0]
        best = probabilities.topk(3).indices.tolist()
        truth = classes.index(row["category"])
        confusion[truth, best[0]] += 1
        right += best[0] == truth
        top3 += truth in best
        group_right += GROUP[classes[best[0]]] == GROUP[row["category"]]
        if best[0] != truth:
            wrong[(row["category"], classes[best[0]])] += 1
        # Skärpa som på Pi:n: variansen av Laplace på gråskalan.
        sharpness = cv2.Laplacian(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()
        tracks[row["product"]].append((sharpness, best[0] == truth))
    per_track = [max(crops)[1] for crops in tracks.values()]
    result = classification_metrics(confusion, classes)
    result.update({"category_accuracy": right / len(rows), "group_accuracy": group_right / len(rows), "top3_accuracy": top3 / len(rows),
                   "track_accuracy": sum(per_track) / len(per_track), "test_crops": len(rows), "test_tracks": len(per_track),
                   "common_mistakes": [f"{t} -> {g}: {n}" for (t, g), n in wrong.most_common(10)]})
    if not quiet:
        print(f"Rätt kategori {result['category_accuracy']:.0%}, rätt grupp {result['group_accuracy']:.0%}, rätt bland topp 3 {result['top3_accuracy']:.0%} "
              f"({len(rows)} utklipp). Per spår med skarpaste bilden: {sum(per_track)}/{len(per_track)} ({result['track_accuracy']:.0%}).")
        print("Vanligaste fel:", "; ".join(result["common_mistakes"][:6]))
    return result


# Run
if __name__ == "__main__":
    result = evaluate()
    write_json(Path(CHECKPOINT).parent / "evaluation_real.json", {k: v for k, v in result.items() if k != "confusion_matrix"})
