"""
Преобразования на основе гистограммы
"""

import numpy as np
from .base import Augmentation


class HistogramEqualization(Augmentation):
    """
    Эквализация гистограммы - повышение контраста
    s = T(r) = (L-1) * CDF(r)
    """

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "histogram_equalization"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._equalize_channel(data[:,:,c])
            return result
        else:
            return self._equalize_channel(data)

    def _equalize_channel(self, channel: np.ndarray) -> np.ndarray:
        # Приводим к целым для построения гистограммы
        uint8_channel = np.clip(channel, 0, 255).astype(np.uint8)

        # Гистограмма
        hist, bins = np.histogram(uint8_channel.flatten(), bins=256, range=(0, 256))

        # CDF
        cdf = hist.cumsum()
        cdf_min = cdf[cdf > 0].min()
        total = channel.size

        # Таблица преобразования
        lut = np.zeros(256)
        for i in range(256):
            if cdf[i] > 0:
                lut[i] = ((cdf[i] - cdf_min) / (total - cdf_min)) * 255

        # Применение
        result = np.zeros_like(channel)
        for i in range(channel.shape[0]):
            for j in range(channel.shape[1]):
                idx = int(np.clip(channel[i, j], 0, 255))
                result[i, j] = lut[idx]

        return result


class StatisticalColorCorrection(Augmentation):
    """
    Статистическая цветокоррекция - перенос статистик изображения
    I'(x,y) = (σ_target / σ_source) * (I(x,y) - μ_source) + μ_target
    """

    def __init__(self, target_mean: float = 128, target_std: float = 50):
        super().__init__(target_mean=target_mean, target_std=target_std)

    def _validate_params(self) -> None:
        if self.params['target_std'] <= 0:
            raise ValueError("target_std должен быть > 0")

    @property
    def name(self) -> str:
        return "statistical_color_correction"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        target_mean = self.params['target_mean']
        target_std = self.params['target_std']

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._correct_channel(
                    data[:,:,c], target_mean, target_std
                )
            return result
        else:
            return self._correct_channel(data, target_mean, target_std)

    def _correct_channel(self, channel: np.ndarray,
                         target_mean: float, target_std: float) -> np.ndarray:
        src_mean = np.mean(channel)
        src_std = np.std(channel)

        if src_std < 1e-6:
            return np.full_like(channel, target_mean)

        result = (target_std / src_std) * (channel - src_mean) + target_mean
        return np.clip(result, 0, 255)
