"""Edit the settings below, then run: python main_next.py

Samma träning som main.py men med Next-ViT-Small i stället för ViT-Small: samma data, samma urval och samma test.
Next-ViT blandar faltningar och attention och är byggd för att gå snabbt på riktig hårdvara (TensorRT, NPU:er).
Referens: Li et al. (2022), Next-ViT: Next Generation Vision Transformer for Efficient Deployment in Realistic
Industrial Scenarios. https://arxiv.org/abs/2207.05501

Tränar att känna igen kylvarornas kategorier (utilities/taxonomy.py) från utklippen som Pi:n tar.
Datasetet byggs med prepare_data.py. Varje kategori dras lika ofta, och riktiga kylkamerautklipp väger mer.
Efter varje epok testas modellen på riktiga utklipp från Pi-inspelningar (evaluate.py).
Exportera sedan med compile/export.py (med torch 2.6, samma som på Pi:n).
"""

import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from evaluate import evaluate
from utilities.data import FridgeDataset, balanced_weights, read_annotations, training_transform
from utilities.devices import choose_device
from utilities.files import new_run_folder, write_json
from utilities.model import IMAGE_SIZE, build_classifier, head_parameters
from utilities.plots import plot_training_loss
from utilities.taxonomy import NAMES

ROOT = Path(__file__).resolve().parent

# Settings
DATA = ROOT / "data/fridge_products/annotations.csv"
ARCHITECTURE = "nextvit_small"  # Förtränad på ImageNet (bd_ssld_6m_in1k), se utilities/model.py.
OUTPUT = ROOT / "models/fridge-categories-nextvit"  # Ny mapp för varje träningskörning.
DEVICE = "auto"
SEED = 42
EPOCHS = 10
SAMPLES_PER_EPOCH = 32000  # Bilder per epok (dras med återläggning så att alla kategorier syns lika ofta).
BATCH_SIZE = 64
WORKERS = 6
LEARNING_RATE = 0.00005  # Lite högre än för ViT: faltningsdelarna tål och behöver det.
HEAD_LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
FREEZE_BACKBONE_EPOCHS = 1  # Första epoken lär sig bara det nya sista lagret.
REAL_WEIGHT = 12.0  # Ett riktigt kylkamerautklipp väger som tolv katalogbilder inom sin kategori.
AMP = True


def train():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = choose_device(DEVICE)
    rows = read_annotations(DATA, "train")
    print(f"Tränar på {len(rows):,} bilder i {len(NAMES)} kategorier.")
    dataset = FridgeDataset(rows, NAMES, ROOT, training_transform())
    sampler = WeightedRandomSampler(balanced_weights(rows, REAL_WEIGHT), SAMPLES_PER_EPOCH, replacement=True, generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=WORKERS, pin_memory=device.type == "cuda", drop_last=True,
                        persistent_workers=WORKERS > 0)

    # Create the output folder
    output = new_run_folder(OUTPUT)
    (output / "main_next.py").write_text(Path(__file__).read_text())  # Inställningarna sparas bredvid modellen.
    write_json(output / "classes.json", NAMES)

    # Model and optimizer
    model = build_classifier(len(NAMES), architecture=ARCHITECTURE).to(device)
    head = head_parameters(model)
    backbone = [p for p in model.parameters() if all(p is not h for h in head)]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": LEARNING_RATE}, {"params": head, "lr": HEAD_LEARNING_RATE}], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LEARNING_RATE * 0.1)
    use_amp = AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_function = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    history = []

    # Training loop
    for epoch in range(EPOCHS):
        frozen = epoch < FREEZE_BACKBONE_EPOCHS
        for parameter in backbone:
            parameter.requires_grad_(not frozen)
        model.train()
        loss_sum = correct = count = 0
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = loss_function(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
        scheduler.step()

        # Save checkpoints and training progress (samma format som compile/export.py läser)
        checkpoint = {"format_version": 2, "architecture": ARCHITECTURE, "image_size": IMAGE_SIZE, "model": model.state_dict(), "classes": NAMES,
                      "epoch": epoch + 1, "label_column": "category", "training_images": len(rows)}
        torch.save(checkpoint, output / "last.pth")
        print(f"\nEpok {epoch + 1}/{EPOCHS}: träningsförlust {loss_sum / count:.3f}, träningsträff {correct / count:.1%}", flush=True)
        real = evaluate(output / "last.pth", device)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / count, "train_accuracy": correct / count,
                        "real_category_accuracy": real["category_accuracy"], "real_group_accuracy": real["group_accuracy"], "real_track_accuracy": real["track_accuracy"]})
        write_json(output / "history.json", history)
    plot_training_loss(history, output / "training_loss.png")
    return output / "last.pth"


# Run
if __name__ == "__main__":
    print(train())
