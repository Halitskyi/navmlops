import time
import cv2
import numpy as np


class FeatureExtractor:
    """
    Модуль вилучення низькозатратних статистичних ознак зображення
    для первинного моніторингу фотометричного та статистичного дрейфу.
    """

    def __init__(self):
        self.feature_names = [
            "mean_r",
            "mean_g",
            "mean_b",
            "std_contrast",
            "mean_sobel",
        ]

    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Обчислює 5-вимірний вектор ознак для одного вхідного зображення.

        Parameters:
            image (np.ndarray): Зображення формату (H, W, 3) у колірному просторі RGB (uint8).

        Returns:
            np.ndarray: Вектор ознак shape (5,) типу float32.
        """
        if image is None or image.size == 0:
            raise ValueError("Вхідне зображення порожнє або некоректне.")

        # 1-3. Середні значення інтенсивності каналів R, G, B
        mean_r = float(np.mean(image[:, :, 0]))
        mean_g = float(np.mean(image[:, :, 1]))
        mean_b = float(np.mean(image[:, :, 2]))

        # Переведення у градації сірого для розрахунку яскравості та градієнта
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # 4. Стандартне відхилення яскравості (оцінка контрастності)
        std_contrast = float(np.std(gray))

        # 5. Середня величина градієнта яскравості (оператор Собеля, ksize=3)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sobel_x, sobel_y)
        mean_sobel = float(np.mean(magnitude))

        return np.array(
            [mean_r, mean_g, mean_b, std_contrast, mean_sobel],
            dtype=np.float32,
        )


if __name__ == "__main__":
    # Швидка перевірка коректності та затримки виконання
    extractor = FeatureExtractor()

    # Моделювання 1 тестового кадру 64x64x3 (розмірність EuroSAT)
    dummy_image = np.random.randint(
        0, 256, (64, 64, 3), dtype=np.uint8
    )

    t0 = time.perf_counter()
    features = extractor.extract(dummy_image)
    t_elapsed_ms = (time.perf_counter() - t0) * 1000

    print("--- Тестовий запуск FeatureExtractor ---")
    print(f"Вектор ознак f: {features}")
    print(f"Час обчислення: {t_elapsed_ms:.3f} мс (вимога: < 2.0 мс)")