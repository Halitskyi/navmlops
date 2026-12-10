import os
import torch
import torch.nn as nn


class EuroSATSimpleCNN(nn.Module):
    """
    Легка згорткова нейронна мережа для класифікації зображень EuroSAT (64x64).
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16x16
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def export_onnx_model(output_path: str = "models/eurosat_resnet18.onnx") -> None:
    """
    Експортує модель у формат ONNX із фіксованим тензором (1, 3, 64, 64).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model = EuroSATSimpleCNN(num_classes=10)
    model.eval()

    dummy_input = torch.randn(1, 3, 64, 64, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    print(f"ONNX-модель успішно згенеровано та збережено в '{output_path}'.")


if __name__ == "__main__":
    export_onnx_model()