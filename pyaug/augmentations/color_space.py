"""
Преобразования цветовых пространств: RGB <-> YIQ, Grayscale, Binary
"""

import numpy as np
from .base import Augmentation
from typing import Tuple


class YIQTransform(Augmentation):
    """
    Аугментация в пространстве YIQ
    Позволяет изменять яркость (Y), насыщенность и оттенок (I, Q) независимо
    """

    def __init__(self, y_factor: float = 1.0, i_factor: float = 1.0,
                 q_factor: float = 1.0, y_offset: float = 0):
        super().__init__(
            y_factor=y_factor, i_factor=i_factor,
            q_factor=q_factor, y_offset=y_offset
        )

    @property
    def name(self) -> str:
        return "yiq_transform"

    def _rgb_to_yiq(self, data: np.ndarray) -> np.ndarray:
        """RGB -> YIQ (данные в формате BGR от OpenCV)"""
        b, g, r = data[:,:,0], data[:,:,1], data[:,:,2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        i = 0.596 * r - 0.274 * g - 0.322 * b
        q = 0.211 * r - 0.523 * g + 0.312 * b
        return np.stack([y, i, q], axis=-1)

    def _yiq_to_rgb(self, yiq: np.ndarray) -> np.ndarray:
        """YIQ -> RGB (возвращает BGR для OpenCV)"""
        y, i, q = yiq[:,:,0], yiq[:,:,1], yiq[:,:,2]
        r = y + 0.956 * i + 0.621 * q
        g = y - 0.272 * i - 0.647 * q
        b = y - 1.106 * i + 1.703 * q
        return np.stack([b, g, r], axis=-1)

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) != 3 or data.shape[2] != 3:
            raise ValueError("YIQ преобразование требует RGB изображение")

        yiq = self._rgb_to_yiq(data)

        # Модификация компонент
        yiq[:,:,0] = yiq[:,:,0] * self.params['y_factor'] + self.params['y_offset']
        yiq[:,:,1] = yiq[:,:,1] * self.params['i_factor']
        yiq[:,:,2] = yiq[:,:,2] * self.params['q_factor']

        rgb = self._yiq_to_rgb(yiq)
        return np.clip(rgb, 0, 255)


class GrayscaleTransform(Augmentation):
    """
    Преобразование RGB -> Grayscale
    Использует стандартные веса ITU-R BT.601
    """

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "grayscale"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) != 3:
            return data

        # BGR -> Gray (OpenCV формат)
        gray = 0.114 * data[:,:,0] + 0.587 * data[:,:,1] + 0.299 * data[:,:,2]
        return gray


class BinaryTransform(Augmentation):
    """
    Бинаризация изображения
    Поддерживает фиксированный порог и метод Оцу
    """

    def __init__(self, threshold: float = None, use_otsu: bool = True):
        super().__init__(threshold=threshold, use_otsu=use_otsu)

    @property
    def name(self) -> str:
        return "binary"

    def _otsu_threshold(self, gray: np.ndarray) -> float:
        """Вычисление порога методом Оцу"""
        uint8_gray = np.clip(gray, 0, 255).astype(np.uint8)
        hist, _ = np.histogram(uint8_gray.flatten(), bins=256, range=(0, 256))
        total = gray.size

        sum_total = np.sum(np.arange(256) * hist)
        sum_bg = 0
        weight_bg = 0
        max_variance = 0
        threshold = 0

        for t in range(256):
            weight_bg += hist[t]
            if weight_bg == 0:
                continue

            weight_fg = total - weight_bg
            if weight_fg == 0:
                break

            sum_bg += t * hist[t]
            mean_bg = sum_bg / weight_bg
            mean_fg = (sum_total - sum_bg) / weight_fg

            variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2

            if variance > max_variance:
                max_variance = variance
                threshold = t

        return threshold

    def _apply(self, data: np.ndarray) -> np.ndarray:
        # Преобразование в серое, если нужно
        if len(data.shape) == 3:
            gray = 0.114 * data[:,:,0] + 0.587 * data[:,:,1] + 0.299 * data[:,:,2]
        else:
            gray = data

        # Определение порога
        if self.params['threshold'] is not None:
            thresh = self.params['threshold']
        elif self.params['use_otsu']:
            thresh = self._otsu_threshold(gray)
        else:
            thresh = 127

        # Бинаризация
        binary = np.where(gray > thresh, 255.0, 0.0)
        return binary
