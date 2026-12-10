import os
import sys
import time
from enum import Enum
from pathlib import Path
import numpy as np

# Автоматичне визначення кореня проєкту (D:\navmlops)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from navmlops.buffer.ring_buffer import UncertaintyRingBuffer
from navmlops.drift_monitor.detector import DriftDetector
from navmlops.model_service.inference import ModelService


class PipelineState(Enum):
    NORMAL = "NORMAL"
    DRIFT_DETECTED = "DRIFT_DETECTED"
    STANDBY = "STANDBY"


class MLOpsPipeline:
    """
    Головний оркестратор MLOps-конвеєра для периферійних платформ.
    Автоматично розв'язує абсолютні шляхи до файлів моделі та еталонних ознак.
    """

    def __init__(
        self,
        model_path: str = None,
        reference_features_path: str = None,
        uncertainty_threshold: float = 0.40,
        window_size: int = 100,
        buffer_capacity: int = 50,
    ):
        # Автоматична підстановка абсолютних шляхів від кореня проєкту
        if model_path is None:
            model_path = str(PROJECT_ROOT / "models" / "eurosat_resnet18.onnx")

        if reference_features_path is None:
            reference_features_path = str(
                PROJECT_ROOT / "data" / "processed" / "reference_features.npy"
            )

        self.save_dir = str(PROJECT_ROOT / "data" / "processed")

        # 1. Завантаження еталонних ознак з диска
        if os.path.exists(reference_features_path):
            reference_features = np.load(reference_features_path)
            print(
                f"[Pipeline] Успішно завантажено еталонні ознаки з '{reference_features_path}' shape {reference_features.shape}"
            )
        else:
            print(
                f"[Увага] Файл '{reference_features_path}' не знайдено. Згенеровано генеративний масив."
            )
            reference_features = np.random.normal(
                loc=[120.0, 115.0, 110.0, 45.0, 180.0],
                scale=[10.0, 10.0, 10.0, 5.0, 20.0],
                size=(500, 5),
            )

        self.model_service = ModelService(model_path=model_path)
        self.drift_detector = DriftDetector(
            reference_features=reference_features, window_size=window_size
        )
        self.ring_buffer = UncertaintyRingBuffer(capacity=buffer_capacity)

        self.uncertainty_threshold = uncertainty_threshold
        self.state = PipelineState.NORMAL
        self.total_processed_frames = 0

    def process_frame(self, image: np.ndarray) -> dict:
        t0 = time.perf_counter()
        self.total_processed_frames += 1

        # 1. Інференс через реальний ONNX Runtime
        inference_res = self.model_service.predict(image)

        # 2. Вилучення 5D ознак та статистичний аналіз дрейфу
        drift_res = self.drift_detector.process_frame(image)
        current_features = self.drift_detector.window[-1]

        # 3. Аналіз критеріїв збереження в буфер
        is_high_uncertainty = (
            inference_res["uncertainty"] >= self.uncertainty_threshold
        )
        should_buffer = is_high_uncertainty or drift_res["drift_detected"]

        if should_buffer:
            self.ring_buffer.append(
                image=image,
                predicted_class=inference_res["predicted_class"],
                confidence=inference_res["confidence"],
                uncertainty=inference_res["uncertainty"],
                features=current_features,
            )

        # 4. Перехід станів автомата при дрейфі
        saved_batch_path = ""
        if drift_res["drift_detected"] and self.state == PipelineState.NORMAL:
            self.state = PipelineState.DRIFT_DETECTED
            saved_batch_path = self.ring_buffer.save_to_disk(self.save_dir)
            self.state = PipelineState.STANDBY

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "frame_id": self.total_processed_frames,
            "pipeline_state": self.state.value,
            "predicted_class": inference_res["predicted_class"],
            "confidence": inference_res["confidence"],
            "uncertainty": inference_res["uncertainty"],
            "drift_detected": drift_res["drift_detected"],
            "max_psi": drift_res["max_psi"],
            "max_ks": drift_res["max_ks"],
            "buffered_samples": len(self.ring_buffer),
            "saved_batch_path": saved_batch_path,
            "total_latency_ms": latency_ms,
        }


if __name__ == "__main__":
    print("--- Повноцінне прогонення MLOpsPipeline з реальними еталонними даними ---")
    pipeline = MLOpsPipeline()

    for i in range(1, 106):
        dummy_img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        status = pipeline.process_frame(dummy_img)

        if status["drift_detected"] or i in (1, 100, 105):
            print(
                f"Кадр #{status['frame_id']:03d} | Стан: {status['pipeline_state']} | "
                f"Class: {status['predicted_class']} | Conf: {status['confidence']:.2f} | "
                f"Uncert: {status['uncertainty']:.2f} | Drift: {status['drift_detected']} | "
                f"Buffer: {status['buffered_samples']} | Час: {status['total_latency_ms']:.2f} мс"
            )