import os
import time
import numpy as np
import onnxruntime as ort


class ModelService:
    """
    Сервіс інференсу класифікатора на базі ONNX Runtime з обмеженням
    обчислювальних ресурсів до 1 потоку CPU та оцінкою непевності за ентропією Шеннона.
    """

    def __init__(self, model_path: str, num_classes: int = 10):
        self.model_path = model_path
        self.num_classes = num_classes

        # Конфігурація ONNX Runtime під обмеження периферійних платформ (1 потік CPU)
        self.opts = ort.SessionOptions()
        self.opts.intra_op_num_threads = 1
        self.opts.inter_op_num_threads = 1
        self.opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if os.path.exists(model_path):
            self.session = ort.InferenceSession(
                model_path, self.opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
        else:
            self.session = None
            print(f"[Увага] Файл моделі '{model_path}' не знайдено. Увімкнено режим симуляції.")

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Обчислює Softmax для вектора логітів."""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    @staticmethod
    def compute_shannon_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
        """
        Обчислює нормовану інформаційну ентропію Шеннона U(p) у діапазоні [0, 1]:
        U(p) = - (1 / ln(C)) * sum(p_c * ln(p_c + eps))
        """
        num_classes = len(probs)
        if num_classes <= 1:
            return 0.0

        probs_clipped = np.clip(probs, eps, 1.0)
        entropy = -float(np.sum(probs_clipped * np.log(probs_clipped)))
        norm_entropy = entropy / float(np.log(num_classes))
        return float(np.clip(norm_entropy, 0.0, 1.0))

    def predict(self, image: np.ndarray) -> dict:
        """
        Виконує нормалізацію кадру, однопотоковий інференс та оцінку непевності.

        Parameters:
            image (np.ndarray): Зображення RGB (64, 64, 3) типу uint8.

        Returns:
            dict: Результат класифікації, впевненість та нормована ентропія Шеннона.
        """
        t0 = time.perf_counter()

        # 1. Попередня обробка кадру (HWC -> CHW, нормалізація до [0, 1])
        input_tensor = image.astype(np.float32) / 255.0
        input_tensor = np.transpose(input_tensor, (2, 0, 1))  # (3, 64, 64)
        input_tensor = np.expand_dims(input_tensor, axis=0)  # (1, 3, 64, 64)

        # 2. Виконання інференсу
        if self.session is not None:
            raw_output = self.session.run(None, {self.input_name: input_tensor})[0]
            logits = raw_output[0]
        else:
            logits = np.random.randn(self.num_classes).astype(np.float32)

        # 3. Обчислення ймовірностей та нормованої ентропії Шеннона
        probs = self._softmax(logits)
        predicted_class = int(np.argmax(probs))
        confidence = float(np.max(probs))
        uncertainty = self.compute_shannon_entropy(probs)

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "probabilities": probs.tolist(),
            "latency_ms": latency_ms,
        }


if __name__ == "__main__":
    service = ModelService(model_path="models/eurosat_resnet18.onnx")
    dummy_frame = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    res = service.predict(dummy_frame)

    print("--- Тестовий запуск ModelService ---")
    print(f"Передбачений клас: {res['predicted_class']}")
    print(f"Впевненість (Confidence): {res['confidence']:.4f}")
    print(f"Нормована ентропія (Uncertainty): {res['uncertainty']:.4f}")
    print(f"Час інференсу: {res['latency_ms']:.3f} мс")