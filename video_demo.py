"""YOLO (från GD_tracking) + ViT-kategorier live på en video, som på Pi:n: python video_demo.py [video.mp4]

Varje spår klassas från sin skarpaste bild hittills (exakt YOLO-rutan, minst 32 px), precis som photos_per_track: 1.
Mellanslag pausar, q avslutar. Videon med rutor sparas bredvid modellen.
"""

import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
from utilities.model import image_transform, load_classifier  # noqa: E402

TRACKING = ROOT.parent / "GD_tracking"
DETECTOR = TRACKING / "models/yolo11n-detection-mixed3/train/weights/best.pt"
TRACKER = TRACKING / "bytetrack.yaml"  # Samma inställningar som Pi:n (0.10 / 0.25 / 0.8, 1 s).
CLASSIFIER = ROOT / "models/fridge-categories/last.pth"
VIDEO = TRACKING / "data/test_videos/20261113T091606Z-7012cb0d-fridge-0.0s.mp4"
IGNORE_RIGHT_PIXELS = 450
CONFIDENCE = 0.10
WINDOW_HEIGHT = 700  # Fönstrets höjd i pixlar (bilden skalas ner så att hela fönstret syns på skärmen).
SPEED = 0.5  # Uppspelningshastighet i fönstret: 0.5 = halv fart, 1.0 = normal. Den sparade videon får normal fart.


def main(video_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(str(DETECTOR))
    vit, classes = load_classifier(CLASSIFIER, device)
    vit.eval()
    transform = image_transform()
    best = {}  # spår -> (skärpa, kategori, säkerhet)
    video = cv2.VideoCapture(str(video_path))
    fps = video.get(cv2.CAP_PROP_FPS)
    output = CLASSIFIER.parent / f"{Path(video_path).stem}_yolo_vit.mp4"
    writer = None
    number = 0
    start = time.monotonic()
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frame = frame[:, :frame.shape[1] - IGNORE_RIGHT_PIXELS]
        result = detector.track(frame, imgsz=640, conf=CONFIDENCE, tracker=str(TRACKER), persist=True, verbose=False)[0]
        shown = frame.copy()
        if result.boxes.id is not None:
            for box, track_id, score in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist(), result.boxes.conf.tolist()):
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if min(crop.shape[:2]) >= 32:
                    # Skärpa som på Pi:n: variansen av Laplace på gråskalan (bilden högst 512 px).
                    scale = min(1.0, 512 / max(crop.shape[:2]))
                    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else crop
                    sharpness = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    if track_id not in best or sharpness > best[track_id][0]:
                        with torch.no_grad():
                            image = transform(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                            probabilities = vit(image).softmax(1)[0]
                        best[track_id] = (sharpness, classes[int(probabilities.argmax())], float(probabilities.max()))
                color = tuple(int(c) for c in np.random.default_rng(track_id).integers(60, 255, 3))
                cv2.rectangle(shown, (x1, y1), (x2, y2), color, 6)
                label = f"{track_id} {best[track_id][1]} {best[track_id][2]:.0%}" if track_id in best else f"{track_id}"
                # OpenCV kan inte rita å, ä, ö, så de skrivs om i etiketten på bilden.
                label = label.translate(str.maketrans("åäöÅÄÖ", "aaoAAO"))
                (width, height), _ = cv2.getTextSize(label, 0, 1.5, 4)
                top = max(height + 12, y1)
                cv2.rectangle(shown, (x1, top - height - 12), (x1 + width + 8, top), color, -1)
                cv2.putText(shown, label, (x1 + 4, top - 6), 0, 1.5, (0, 0, 0), 4)
        cv2.putText(shown, f"{number / fps:6.2f}s", (20, shown.shape[0] - 30), 0, 1.6, (255, 255, 255), 4)
        shown = cv2.resize(shown, (shown.shape[1] * 1024 // shown.shape[0] // 2 * 2, 1024))
        if writer is None:
            writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{shown.shape[1]}x{shown.shape[0]}", "-r", str(fps), "-i", "-",
                                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE)
        writer.stdin.write(shown.tobytes())
        cv2.imshow("YOLO + ViT", cv2.resize(shown, (shown.shape[1] * WINDOW_HEIGHT // shown.shape[0], WINDOW_HEIGHT), interpolation=cv2.INTER_AREA))
        # Vänta så att fönstret visar videon i SPEED gånger normal fart.
        wait = start + (number + 1) / (fps * SPEED) - time.monotonic()
        key = cv2.waitKey(max(1, int(wait * 1000))) & 0xFF
        if key == ord(" "):
            key = cv2.waitKey(0) & 0xFF
            start = time.monotonic() - (number + 1) / (fps * SPEED)  # Fortsätt i samma takt efter paus.
        if key == ord("q"):
            break
        number += 1
    writer.stdin.close()
    writer.wait()
    cv2.destroyAllWindows()
    print(f"Sparad: {output}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else VIDEO)
