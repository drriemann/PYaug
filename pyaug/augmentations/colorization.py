"""
Восстановление цветности изображения
На основе индексной таблицы интенсивности и статистики эталонов
"""

import numpy as np
from typing import List, Optional
from .base import Augmentation


class Colorization(Augmentation):
    """
    Восстановление цветности grayscale изображения
    Использует таблицу соответствия интенсивность -> цвет,
    построенную на основе эталонных изображений
    """

    def __init__(self, reference_images: Optional[List[np.ndarray]] = None):
        super().__init__()
        self._color_table = None
        if reference_images:
            self.build_color_table(reference_images)

    @property
    def name(self) -> str:
        return "colorization"

    def build_color_table(self, reference_images: List[np.ndarray]) -> None:
        """
        Построение таблицы соответствия интенсивность -> средний цвет
        Для каждого уровня интенсивности (0-255) находим средний RGB цвет
        """
        color_sums = np.zeros((256, 3), dtype=np.float64)
        color_counts = np.zeros(256, dtype=np.int64)

        for img in reference_images:
            if len(img.shape) != 3 or img.shape[2] != 3:
                continue

            # Вычисляем яркость для каждого пикселя
            gray = (0.114 * img[:,:,0] + 0.587 * img[:,:,1] + 0.299 * img[:,:,2])
            gray = np.clip(gray, 0, 255).astype(np.int32)

            # Собираем статистику цветов для каждого уровня яркости
            for i in range(256):
                mask = (gray == i)
                if np.any(mask):
                    color_sums[i] += np.sum(img[mask], axis=0)
                    color_counts[i] += np.sum(mask)

        # Вычисляем средние цвета
        self._color_table = np.zeros((256, 3), dtype=np.float32)
        for i in range(256):
            if color_counts[i] > 0:
                self._color_table[i] = color_sums[i] / color_counts[i]
            else:
                # Интерполяция для пустых интенсивностей
                self._color_table[i] = [i, i, i]

        # Сглаживание таблицы для более естественных переходов
        self._smooth_table()

    def _smooth_table(self, window: int = 5) -> None:
        """Сглаживание таблицы цветов"""
        if self._color_table is None:
            return

        smoothed = np.zeros_like(self._color_table)
        half = window // 2

        for i in range(256):
            start = max(0, i - half)
            end = min(256, i + half + 1)
            smoothed[i] = np.mean(self._color_table[start:end], axis=0)

        self._color_table = smoothed

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if self._color_table is None:
            raise ValueError("Таблица цветов не инициализирована. "
                           "Вызовите build_color_table() с эталонными изображениями")

        # Преобразуем в grayscale если нужно
        if len(data.shape) == 3:
            gray = 0.114 * data[:,:,0] + 0.587 * data[:,:,1] + 0.299 * data[:,:,2]
        else:
            gray = data

        gray = np.clip(gray, 0, 255).astype(np.int32)

        # Применяем таблицу цветов
        h, w = gray.shape
        result = np.zeros((h, w, 3), dtype=np.float32)

        for i in range(h):
            for j in range(w):
                intensity = gray[i, j]
                result[i, j] = self._color_table[intensity]

        return result

    def set_color_table(self, table: np.ndarray) -> None:
        """Установка готовой таблицы цветов"""
        if table.shape != (256, 3):
            raise ValueError("Таблица должна иметь размер (256, 3)")
        self._color_table = table.astype(np.float32)
