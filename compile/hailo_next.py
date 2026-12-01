"""Steg 2 av 2 för Hailo-8: kvantisera och kompilera Next-ViT till en HEF. Körs efter compile/onnx_next.py med Hailos miljö:
    ~/Projects/GD/GD_tracking/compile/.venv/bin/python compile/hailo_next.py

Hailo räknar med 8-bitars heltal. Kalibreringsbilderna visar vilka värden som förekommer, och sedan testas
modellen i Hailos emulator på samma riktiga kylutklipp som evaluate.py, före och efter kvantiseringen.
HEF-filen får uint8 RGB 224x224 (samma förberedelse som image_transform) och ger kategoripoäng och embedding.
Kopiera sedan nextvit_small.hef och classes.txt (från models/fridge-categories-nextvit/) till GD_software/vit/ på Pi:n.
"""
import json
from pathlib import Path

import numpy as np
import onnx
from hailo_sdk_client import ClientRunner, InferenceContext
from onnxsim import simplify

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "compile/build"
OUTPUT = ROOT / "models/fridge-categories-nextvit"
NUMBER_OF_CLASSES = 171
FINETUNE = False  # Hailos recept tränar om kvantiseringen lite (bättre träffsäkerhet) men det tar lång tid utan GPU.

# Hailos eget recept för Next-ViT-S (hailo_model_zoo, cfg/alls/generic/nextvit_small.alls) med vår normalisering.
# Viktigast: additionerna slås inte ihop och räknas med 16 bitar, och kompilatorn gör inga egna omformningar.
MODEL_SCRIPT = f"""
normalization1 = normalization([127.5, 127.5, 127.5], [127.5, 127.5, 127.5])
model_optimization_config(calibration, batch_size=16, calibset_size=1024)
model_optimization_config(globals, multiproc_policy=disabled)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
pre_quantization_optimization(matmul_correction, layers={{matmul*}}, correction_type=zp_comp_block)
quantization_param({{ew_add*}}, precision_mode=a16_w16)
post_quantization_optimization(finetune, policy={"enabled" if FINETUNE else "disabled"}, batch_size=4)
model_optimization_flavor(optimization_level=0, compression_level=0)
allocator_param(enable_auto_spatial_reshapes=False, enable_auto_spatial_collapse=False)
"""


def accuracy(runner, context, images, test):
    """Andel rätt kategori och rätt grupp på testutklippen."""
    with runner.infer_context(context) as session:
        outputs = runner.infer(session, images)
    logits = next(o.reshape(len(images), -1) for o in outputs if o.size == len(images) * NUMBER_OF_CLASSES)
    best, truth, groups = logits.argmax(1), test["truth"], test["class_groups"]
    right = np.mean(best == np.array(truth))
    group_right = np.mean([groups[b] == groups[t] for b, t in zip(best, truth)])
    return float(right), float(group_right)


if __name__ == "__main__":
    # Förenkla grafen först. Annars lämnar Hailos tolk kvar extra utgångar inne i attention-blocken (e_mhsa/v/Add).
    simple, _ = simplify(onnx.load(BUILD / "nextvit_small.onnx"))
    onnx.save(simple, BUILD / "nextvit_small_simple.onnx")
    runner = ClientRunner(hw_arch="hailo8")
    runner.translate_onnx_model(str(BUILD / "nextvit_small_simple.onnx"), "gd_nextvit_small")
    # Bilden kommer som 0-255. (x - 127.5) / 127.5 är samma som Normalize(0.5, 0.5) i träningen.
    runner.load_model_script(MODEL_SCRIPT)
    runner.optimize(np.load(BUILD / "calibration.npy").astype(np.float32))
    runner.save_har(str(BUILD / "nextvit_small_quantized.har"))

    # Träffsäkerhet i Hailos emulator: med flyttal (inklusive normaliseringen) och med 8/16 bitar som på Hailo.
    test = json.loads((BUILD / "test.json").read_text())
    images = np.load(BUILD / "test.npy").astype(np.float32)
    before = accuracy(runner, InferenceContext.SDK_FP_OPTIMIZED, images, test)
    after = accuracy(runner, InferenceContext.SDK_QUANTIZED, images, test)
    print(f"Flyttal: rätt kategori {before[0]:.0%}, rätt grupp {before[1]:.0%}")
    print(f"Kvantiserad (Hailo): rätt kategori {after[0]:.0%}, rätt grupp {after[1]:.0%}", flush=True)

    (OUTPUT / "nextvit_small.hef").write_bytes(runner.compile())
    (OUTPUT / "hailo_accuracy.json").write_text(json.dumps({"float": before, "quantized": after}))
    print(OUTPUT / "nextvit_small.hef", flush=True)
