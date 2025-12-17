"""
Алгоритмы сглаживания/удаления шума
"""

import numpy as np
from .base import Augmentation


class MeanFilter(Augmentation):
    """
    Усредняющий фильтр (Box filter)
    Каждый пиксель заменяется средним значением окрестности
    """

    def __init__(self, kernel_size: int = 3):
        super().__init__(kernel_size=kernel_size)

    def _validate_params(self) -> None:
        ks = self.params['kernel_size']
        if ks < 1 or ks % 2 == 0:
            raise ValueError("kernel_size должен быть нечётным положительным числом")

    @property
    def name(self) -> str:
        return "mean_filter"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        ks = self.params['kernel_size']
        pad = ks // 2

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._filter_channel(data[:,:,c], ks, pad)
            return result
        else:
            return self._filter_channel(data, ks, pad)

    def _filter_channel(self, channel: np.ndarray, ks: int, pad: int) -> np.ndarray:
        padded = np.pad(channel, pad, mode='reflect')
        result = np.zeros_like(channel)
        h, w = channel.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+ks, j:j+ks]
                result[i, j] = np.mean(window)

        return result


class GaussianFilter(Augmentation):
    """
    Фильтр Гаусса - взвешенное сглаживание
    G(x,y) = (1/(2πσ²)) * exp(-(x²+y²)/(2σ²))
    """

    def __init__(self, kernel_size: int = 5, sigma: float = 1.0):
        super().__init__(kernel_size=kernel_size, sigma=sigma)
        self._kernel = None

    def _validate_params(self) -> None:
        ks = self.params['kernel_size']
        if ks < 1 or ks % 2 == 0:
            raise ValueError("kernel_size должен быть нечётным положительным числом")
        if self.params['sigma'] <= 0:
            raise ValueError("sigma должен быть > 0")

    @property
    def name(self) -> str:
        return "gaussian_filter"

    def _create_kernel(self) -> np.ndarray:
        ks = self.params['kernel_size']
        sigma = self.params['sigma']
        center = ks // 2

        kernel = np.zeros((ks, ks))
        for i in range(ks):
            for j in range(ks):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))

        return kernel / kernel.sum()

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if self._kernel is None:
            self._kernel = self._create_kernel()

        ks = self.params['kernel_size']
        pad = ks // 2

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._convolve(data[:,:,c], pad)
            return result
        else:
            return self._convolve(data, pad)

    def _convolve(self, channel: np.ndarray, pad: int) -> np.ndarray:
        padded = np.pad(channel, pad, mode='reflect')
        result = np.zeros_like(channel)
        h, w = channel.shape
        ks = self.params['kernel_size']

        for i in range(h):
            for j in range(w):
                window = padded[i:i+ks, j:j+ks]
                result[i, j] = np.sum(window * self._kernel)

        return result


class MedianFilter(Augmentation):
    """
    Медианный фильтр - нелинейный фильтр
    Эффективен против импульсного (соль-перец) шума
    """

    def __init__(self, kernel_size: int = 3):
        super().__init__(kernel_size=kernel_size)

    def _validate_params(self) -> None:
        ks = self.params['kernel_size']
        if ks < 1 or ks % 2 == 0:
            raise ValueError("kernel_size должен быть нечётным положительным числом")

    @property
    def name(self) -> str:
        return "median_filter"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        ks = self.params['kernel_size']
        pad = ks // 2

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._filter_channel(data[:,:,c], ks, pad)
            return result
        else:
            return self._filter_channel(data, ks, pad)

    def _filter_channel(self, channel: np.ndarray, ks: int, pad: int) -> np.ndarray:
        padded = np.pad(channel, pad, mode='reflect')
        result = np.zeros_like(channel)
        h, w = channel.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+ks, j:j+ks]
                result[i, j] = np.median(window)

        return result
