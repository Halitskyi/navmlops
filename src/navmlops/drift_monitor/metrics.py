import time
import numpy as np
from scipy.stats import ks_2samp


class DriftMetrics:
    """
    Клас для обчислення статистичних метрик дрейфу даних (PSI та KS-тест)
    між базовим (еталонним) розподілом та поточним ковзним вікном.
    """

    def __init__(self, bins: int = 10, eps: float = 1e-4):
        self.bins = bins
        self.eps = eps

    def calculate_psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """
        Обчислює Population Stability Index (PSI) для однієї ознаки.

        Parameters:
            reference (np.ndarray): Еталонний вектор ознаки (базовий датасет).
            current (np.ndarray): Поточний вектор ознаки (вхідне ковзне вікно).

        Returns:
            float: Значення метрики PSI.
        """
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        # Визначення меж бінів на основі об'єднаного діапазону
        min_val = min(np.min(reference), np.min(current))
        max_val = max(np.max(reference), np.max(current))

        # Додаємо мікро-зсув для уникнення помилок на межах
        bin_edges = np.linspace(min_val - 1e-5, max_val + 1e-5, self.bins + 1)

        # Підрахунок кількості елементів у кожному біні
        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)

        # Переведення у частки (пропорції)
        P = ref_counts / len(reference)
        Q = cur_counts / len(current)

        # Згладжування (smoothing) для запобігання діленню на нуль та log(0)
        P = np.where(P == 0, self.eps, P)
        Q = np.where(Q == 0, self.eps, Q)

        # Формула PSI: sum((Q - P) * ln(Q / P))
        psi_value = np.sum((Q - P) * np.log(Q / P))
        return float(psi_value)

    @staticmethod
    def calculate_ks(reference: np.ndarray, current: np.ndarray) -> float:
        """
        Обчислює статистику двохвибіркового тесту Колмогорова-Смирнова (KS statistic D).

        Parameters:
            reference (np.ndarray): Еталонна вибірка.
            current (np.ndarray): Поточна вибірка з ковзного вікна.

        Returns:
            float: Статистика KS (максимальна відстань D між кумулятивними розподілами).
        """
        if len(reference) == 0 or len(current) == 0:
            return 0.0

        # Використовуємо Scipy для обчислення статистики D
        result = ks_2samp(reference, current)
        return float(result.statistic)


if __name__ == "__main__":
    np.random.seed(42)
    metrics_calculator = DriftMetrics(bins=10)

    # 1. Базовий розподіл (500 зразків)
    ref_data = np.random.normal(loc=100.0, scale=15.0, size=500)

    # 2. Поточне вікно БЕЗ дрейфу (100 зразків)
    curr_no_drift = np.random.normal(loc=100.5, scale=14.8, size=100)

    # 3. Поточне вікно З ДРЕЙФОМ (зсув середнього значення на +10)
    curr_with_drift = np.random.normal(loc=110.0, scale=15.0, size=100)

    print("--- 1. Тест за відсутності дрейфу ---")
    t0 = time.perf_counter()
    psi_normal = metrics_calculator.calculate_psi(ref_data, curr_no_drift)
    ks_normal = metrics_calculator.calculate_ks(ref_data, curr_no_drift)
    t_calc = (time.perf_counter() - t0) * 1000

    print(f"PSI: {psi_normal:.4f} (поріг 0.25) | KS: {ks_normal:.4f} (поріг 0.15)")
    print(f"Час обчислення метрик: {t_calc:.3f} мс")

    print("\n--- 2. Тест при наявності дрейфу ---")
    psi_drift = metrics_calculator.calculate_psi(ref_data, curr_with_drift)
    ks_drift = metrics_calculator.calculate_ks(ref_data, curr_with_drift)
    print(f"PSI: {psi_drift:.4f} | KS: {ks_drift:.4f}")

    # Перевірка спрацювання тригерів
    drift_detected = (psi_drift > 0.25) or (ks_drift > 0.15)
    print(f"Сигнал тригера дрейфу: {drift_detected}")