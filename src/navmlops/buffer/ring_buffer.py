from dataclasses import dataclass, field
import os
from pathlib import Path
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class BufferEntry:
    """
    Структура даних для збереження інформації про кадр із високою непевністю
    або виявленим дрейфом.
    """

    image: np.ndarray
    predicted_class: int
    confidence: float
    uncertainty: float
    features: np.ndarray
    timestamp: float = field(default_factory=time.time)


class UncertaintyRingBuffer:
    """
    Кільцевий буфер (Ring Buffer) фіксованої ємності для безпечного збереження
    зразків даних на периферійних платформах без ризику переповнення ОЗП (OOM).
    """

    def __init__(self, capacity: int = 100):
        if capacity <= 0:
            raise ValueError("Ємність буфера повинна бути більше 0.")

        self.capacity = capacity
        self._buffer: list[BufferEntry] = []
        self._head = 0

    def append(
        self,
        image: np.ndarray,
        predicted_class: int,
        confidence: float,
        uncertainty: float,
        features: np.ndarray,
    ) -> None:
        """Додає новий кадр та його метадані до буфера з витісненням FIFO при заповненні."""
        entry = BufferEntry(
            image=image.copy(),
            predicted_class=predicted_class,
            confidence=confidence,
            uncertainty=uncertainty,
            features=features.copy(),
            timestamp=time.time(),
        )

        if len(self._buffer) < self.capacity:
            self._buffer.append(entry)
        else:
            self._buffer[self._head] = entry
            self._head = (self._head + 1) % self.capacity

    def get_all(self) -> list[BufferEntry]:
        """Повертає всі елементи буфера у хронологічному порядку (від найстарішого до найновішого)."""
        if len(self._buffer) < self.capacity:
            return list(self._buffer)
        return self._buffer[self._head :] + self._buffer[: self._head]

    def is_full(self) -> bool:
        """Перевіряє, чи буфер заповнений повністю."""
        return len(self._buffer) == self.capacity

    def clear(self) -> None:
        """Очищає буфер після вивантаження даних."""
        self._buffer.clear()
        self._head = 0

    def save_to_disk(self, output_dir: str | None = None) -> str:
        """
        Зберігає накопичені аномальні кадри та метадані на диск у форматі .npz.
        """
        target_dir = output_dir or str(PROJECT_ROOT / "data" / "processed")
        os.makedirs(target_dir, exist_ok=True)
        entries = self.get_all()

        if len(entries) == 0:
            return ""

        images = np.array([e.image for e in entries])
        metadata = {
            "predicted_class": np.array([e.predicted_class for e in entries]),
            "confidence": np.array([e.confidence for e in entries]),
            "uncertainty": np.array([e.uncertainty for e in entries]),
            "timestamps": np.array([e.timestamp for e in entries]),
            "features": np.array([e.features for e in entries]),
        }

        archive_filename = f"drift_batch_{int(time.time())}.npz"
        archive_path = os.path.join(target_dir, archive_filename)
        np.savez_compressed(archive_path, images=images, **metadata)

        return archive_path

    def __len__(self) -> int:
        return len(self._buffer)