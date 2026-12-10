from collections import deque
import time
import numpy as np

from navmlops.drift_monitor.feature_extractor import FeatureExtractor
from navmlops.drift_monitor.metrics import DriftMetrics


class DriftDetector:
    """
    Головний клас моніторингу дрейфу вхідного потоку зображень.
    Акумулює ознаки у ковзне вікно розміром N і порівнює їх з еталонним датасетом.
    """

    def __init__(
        self,
        reference_features: np.ndarray,
        window_size: int = 100,
        psi_threshold: float = 0.25,
        ks_threshold: float = 0.15,
        bins: int = 10,
    ):
        """
        Parameters:
            reference_features (np.ndarray): Базова матриця ознак shape (M, 5).
            window_size (int): Розмір ковзного вікна N.
            psi_threshold (float): Поріг для метрики PSI.
            ks_threshold (float): Поріг для статистики KS.
            bins (int): Кількість бінів для гістограм.
        """
        if reference_features.ndim != 2 or reference_features.shape[1] != 5:
            raise ValueError("reference_features повинен мати розмірність (M, 5).")

        self.reference_features = reference_features
        self.window_size = window_size
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold

        self.extractor = FeatureExtractor()
        self.metrics_calculator = DriftMetrics(bins=bins)

        # Кільцевий буфер ковзного вікна для 5 ознак
        self.window = deque(maxlen=window_size)

    def process_frame(self, image: np.ndarray) -> dict:
        """
        Обробляє один кадр: вилучає ознаки, додає у вікно та перевіряє на дрейф.

        Returns:
            dict: Словник із результатами аналізу та статусом дрейфу.
        """
        t0 = time.perf_counter()

        # 1. Вилучення 5-вимірного вектора ознак
        features = self.extractor.extract(image)
        self.window.append(features)

        result = {
            "drift_detected": False,
            "window_full": len(self.window) == self.window_size,
            "max_psi": 0.0,
            "max_ks": 0.0,
            "feature_psi": [],
            "feature_ks": [],
            "latency_ms": 0.0,
        }

        # 2. Розрахунок метрик виконується лише при заповненому вікні
        if result["window_full"]:
            current_window_arr = np.array(self.window)  # shape (N, 5)

            feature_psi = []
            feature_ks = []

            for i in range(5):
                ref_col = self.reference_features[:, i]
                cur_col = current_window_arr[:, i]

                psi_val = self.metrics_calculator.calculate_psi(ref_col, cur_col)
                ks_val = self.metrics_calculator.calculate_ks(ref_col, cur_col)

                feature_psi.append(psi_val)
                feature_ks.append(ks_val)

            max_psi = float(np.max(feature_psi))
            max_ks = float(np.max(feature_ks))

            # Тригер: фіксація дрейфу хоча б за однією з метрик
            drift_detected = (max_psi > self.psi_threshold) or (max_ks > self.ks_threshold)

            result.update(
                {
                    "drift_detected": drift_detected,
                    "max_psi": max_psi,
                    "max_ks": max_ks,
                    "feature_psi": feature_psi,
                    "feature_ks": feature_ks,
                }
            )

        result["latency_ms"] = (time.perf_counter() - t0) * 1000
        return result


if __name__ == "__main__":
    np.random.seed(42)

    # 1. Генерація штучних еталонних ознак для 500 зображень EuroSAT
    dummy_reference = np.random.normal(
        loc=[120.0, 115.0, 110.0, 45.0, 180.0],
        scale=[10.0, 10.0, 10.0, 5.0, 20.0],
        size=(500, 5),
    )

    detector = DriftDetector(reference_features=dummy_reference, window_size=100)

    print("--- Симуляція потокової обробки кадрів ---")

    # 2. Подаємо 99 кадрів без дрейфу (наповнення вікна)
    for _ in range(99):
        img = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        res = detector.process_frame(img)

    print(f"Стан після 99 кадрів: window_full={res['window_full']}, drift={res['drift_detected']}")

    # 3. 100-й кадр (вікно заповнилося -> перший розрахунок метрик)
    img_100 = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    res_100 = detector.process_frame(img_100)

    print("\n--- Результат на 100-му кадрі ---")
    print(f"Вікно заповнено: {res_100['window_full']}")
    print(f"Max PSI: {res_100['max_psi']:.4f} | Max KS: {res_100['max_ks']:.4f}")
    print(f"Дрейф виявлено: {res_100['drift_detected']}")
    print(f"Загальний час обробки кадру: {res_100['latency_ms']:.3f} мс")