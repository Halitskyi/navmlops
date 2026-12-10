import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from sklearn.metrics import accuracy_score, f1_score


class CompactNavCNN(nn.Module):
    """Параметризована компактна CNN для периферійної навігаційної класифікації."""

    def __init__(self, num_classes: int = 10, base_channels: int = 16, num_blocks: int = 3):
        super().__init__()
        layers = []
        in_ch = 3
        ch = base_channels
        for _ in range(num_blocks):
            layers.extend([
                nn.Conv2d(in_ch, ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_ch = ch
            ch *= 2

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class _NumpyCalibrationReader(CalibrationDataReader):
    """Калібрувальний рідер для статичного INT8-квантування в ONNX Runtime."""

    def __init__(self, input_name: str, calib_images: np.ndarray):
        self.input_name = input_name
        self.data = iter([{input_name: img[np.newaxis, ...]} for img in calib_images])

    def get_next(self) -> dict | None:
        return next(self.data, None)


class CompressionModule:
    """Експорт моделі у ONNX, статичне 8-розрядне квантування та контроль втрати точності."""

    @staticmethod
    def export_onnx(model: nn.Module, path: str, input_shape: tuple = (1, 3, 64, 64)) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        model.eval()
        dummy_input = torch.randn(*input_shape, dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy_input,
            path,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
        )
        return path

    @staticmethod
    def quantize_int8(onnx_fp32_path: str, onnx_int8_path: str, calib_images_nchw: np.ndarray) -> str:
        os.makedirs(os.path.dirname(onnx_int8_path) or ".", exist_ok=True)
        reader = _NumpyCalibrationReader("input", calib_images_nchw[:100].astype(np.float32))
        quantize_static(
            model_input=onnx_fp32_path,
            model_output=onnx_int8_path,
            calibration_data_reader=reader,
            quant_format=QuantFormat.QOperator,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        return onnx_int8_path

    @staticmethod
    def verify_quantization_quality(
        fp32_path: str,
        int8_path: str,
        val_x_nchw: np.ndarray,
        val_y: np.ndarray,
        delta_a: float = 0.02,
    ) -> tuple[bool, dict]:
        """
        Перевіряє, що падіння точності після INT8-квантування не перевищує поріг delta_a:
        Acc(FP32) - Acc(INT8) <= delta_a.
        """
        if len(val_x_nchw) == 0:
            return True, {"fp32_acc": 0.0, "int8_acc": 0.0, "acc_drop": 0.0, "delta_a": delta_a}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1

        sess_fp32 = ort.InferenceSession(fp32_path, sess_options=opts, providers=["CPUExecutionProvider"])
        sess_int8 = ort.InferenceSession(int8_path, sess_options=opts, providers=["CPUExecutionProvider"])

        preds_fp32, preds_int8 = [], []
        for i in range(len(val_x_nchw)):
            inp = val_x_nchw[i : i + 1].astype(np.float32)
            out_fp32 = sess_fp32.run(None, {"input": inp})[0]
            out_int8 = sess_int8.run(None, {"input": inp})[0]
            preds_fp32.append(int(np.argmax(out_fp32, axis=1)[0]))
            preds_int8.append(int(np.argmax(out_int8, axis=1)[0]))

        fp32_acc = float(accuracy_score(val_y, preds_fp32))
        int8_acc = float(accuracy_score(val_y, preds_int8))
        acc_drop = round(max(0.0, fp32_acc - int8_acc), 4)

        stats = {
            "fp32_acc": round(fp32_acc, 4),
            "int8_acc": round(int8_acc, 4),
            "acc_drop": acc_drop,
            "delta_a": delta_a,
        }
        return acc_drop <= delta_a, stats


class ModelingService:
    """Пошук архітектури з урахуванням бюджету ресурсів (критерій Macro-F1) та донавчання."""

    CANDIDATE_CONFIGS = [
        {"name": "NanoCNN", "base_channels": 12, "num_blocks": 3},
        {"name": "MicroCNN", "base_channels": 16, "num_blocks": 3},
        {"name": "BaseCNN", "base_channels": 24, "num_blocks": 3},
        {"name": "DeepCNN", "base_channels": 32, "num_blocks": 4},
    ]

    @staticmethod
    def _to_nchw(images: np.ndarray) -> np.ndarray:
        imgs = images.astype(np.float32)
        if imgs.size > 0 and imgs.max() > 1.0:
            imgs /= 255.0
        if imgs.ndim == 4 and imgs.shape[-1] == 3:
            imgs = np.transpose(imgs, (0, 3, 1, 2))
        return imgs

    def profile_onnx_candidate(self, onnx_path: str, n_runs: int = 50) -> dict:
        """Вимірювання розміру моделі та однопотокового часу інференсу."""
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])

        dummy = np.random.randn(1, 3, 64, 64).astype(np.float32)
        for _ in range(5):
            session.run(None, {"input": dummy})

        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            session.run(None, {"input": dummy})
            latencies.append((time.perf_counter() - t0) * 1000.0)

        return {
            "size_mb": round(size_mb, 3),
            "latency_ms": round(float(np.median(latencies)), 3),
        }

    def select_best_candidate(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        budget: dict,
        num_classes: int = 10,
        epochs: int = 5,
        seed: int = 42,
        tmp_dir: str = "artifacts/candidates",
    ) -> tuple[nn.Module, dict]:
        """
        Відсіює архітектури поза ресурсним бюджетом до повного навчання
        та обирає найкращого кандидата за критерієм Macro-F1.
        """
        torch.manual_seed(seed)
        x_tr = torch.tensor(self._to_nchw(train_x))
        y_tr = torch.tensor(train_y, dtype=torch.long)
        x_val = torch.tensor(self._to_nchw(val_x))
        y_val = torch.tensor(val_y, dtype=torch.long)

        best_model = None
        best_meta = {"val_macro_f1": -1.0, "val_acc": -1.0}

        for cfg in self.CANDIDATE_CONFIGS:
            model = CompactNavCNN(num_classes, cfg["base_channels"], cfg["num_blocks"])
            probe_path = os.path.join(tmp_dir, f"{cfg['name']}_probe.onnx")
            CompressionModule.export_onnx(model, probe_path)
            prof = self.profile_onnx_candidate(probe_path)

            if prof["size_mb"] > budget.get("max_size_mb", 2.0) or prof["latency_ms"] > budget.get("max_latency_ms", 15.0):
                continue

            model = self._train_loop(model, x_tr, y_tr, epochs=epochs, lr=1e-3)
            val_metrics = self.evaluate_metrics(model, x_val, y_val)

            is_better = (val_metrics["macro_f1"], val_metrics["accuracy"]) > (
                best_meta["val_macro_f1"],
                best_meta["val_acc"],
            )
            if is_better:
                best_model = model
                best_meta = {
                    **cfg,
                    **prof,
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_acc": val_metrics["accuracy"],
                }

        if best_model is None:
            raise RuntimeError("Жодна з кандидатних архітектур не вкладається у заданий бюджет ресурсів.")
        return best_model, best_meta

    def fine_tune_on_buffer(
        self,
        model: nn.Module,
        npz_path: str,
        base_x: np.ndarray,
        base_y: np.ndarray,
        epochs: int = 3,
        lr: float = 3e-4,
        seed: int = 42,
    ) -> nn.Module:
        """Інкрементальне донавчання на кадрах із drift_batch_*.npz з реплеєм базової вибірки."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        archive = np.load(npz_path)
        buf_images = archive["images"]
        buf_labels = archive["true_labels"] if "true_labels" in archive else archive["predicted_class"]

        replay_size = min(len(base_x), max(len(buf_images) * 2, 100))
        replay_idx = rng.choice(len(base_x), size=replay_size, replace=False)

        comb_x = np.concatenate([self._to_nchw(base_x[replay_idx]), self._to_nchw(buf_images)], axis=0)
        comb_y = np.concatenate([base_y[replay_idx], buf_labels], axis=0)

        return self._train_loop(
            model,
            torch.tensor(comb_x),
            torch.tensor(comb_y, dtype=torch.long),
            epochs=epochs,
            lr=lr,
        )

    @staticmethod
    def _train_loop(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int, lr: float) -> nn.Module:
        loader = DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()
        model.eval()
        return model

    @staticmethod
    def evaluate_metrics(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> dict:
        model.eval()
        with torch.no_grad():
            preds = model(x).argmax(dim=1).cpu().numpy()
            y_true = y.cpu().numpy()
            acc = float(accuracy_score(y_true, preds))
            macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
            return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}

    @staticmethod
    def evaluate_accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        return ModelingService.evaluate_metrics(model, x, y)["accuracy"]