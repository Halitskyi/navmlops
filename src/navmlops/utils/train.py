import os
import sys
from pathlib import Path

# Абсолютне визначення кореня проєкту D:\navmlops
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import EuroSAT

from navmlops.drift_monitor.feature_extractor import FeatureExtractor
from navmlops.utils.export_onnx import EuroSATSimpleCNN


def train_and_prepare_baseline(
    data_dir: str = None,
    model_output_path: str = None,
    ref_features_output_path: str = None,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 0.001,
) -> None:
    if data_dir is None:
        data_dir = str(PROJECT_ROOT / "data" / "raw")
    if model_output_path is None:
        model_output_path = str(PROJECT_ROOT / "models" / "eurosat_resnet18.onnx")
    if ref_features_output_path is None:
        ref_features_output_path = str(
            PROJECT_ROOT / "data" / "processed" / "reference_features.npy"
        )

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.dirname(ref_features_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)

    print(f"--- 1. Завантаження та підготовка датасету EuroSAT у '{data_dir}' ---")
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = EuroSAT(root=data_dir, download=True, transform=transform)
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Датасет готовий. Всього зображень: {total_size} (Train: {train_size}, Val: {val_size})")

    print("\n--- 2. Навчання моделі EuroSATSimpleCNN ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EuroSATSimpleCNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = (correct / total) * 100.0

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = (val_correct / val_total) * 100.0
        print(f"Епоха [{epoch}/{epochs}] | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    print("\n--- 3. Експорт навченої моделі в ONNX ---")
    model.eval().to("cpu")
    dummy_input = torch.randn(1, 3, 64, 64, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        model_output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"Навчену ONNX-модель збережено в: '{model_output_path}'")

    print("\n--- 4. Вилучення 5D еталонного вектора ознак для MLOps-моніторингу ---")
    extractor = FeatureExtractor()
    ref_features_list = []

    eval_count = 0
    max_ref_samples = 500

    for images, _ in train_loader:
        np_images = (images.permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)

        for img in np_images:
            feats = extractor.extract(img)
            ref_features_list.append(feats)
            eval_count += 1
            if eval_count >= max_ref_samples:
                break
        if eval_count >= max_ref_samples:
            break

    reference_features = np.array(ref_features_list, dtype=np.float32)
    np.save(ref_features_output_path, reference_features)
    print(f"Матрицю еталонних ознак shape {reference_features.shape} збережено в '{ref_features_output_path}'")


if __name__ == "__main__":
    train_and_prepare_baseline()