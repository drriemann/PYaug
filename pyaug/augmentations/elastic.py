"""
Elastic Deformation - уникальный алгоритм аугментации
Особенно эффективен для спутниковых изображений, имитирует искажения рельефа
"""

import numpy as np
from .base import Augmentation


class ElasticDeformation(Augmentation):
    """
    Упругая деформация изображения

    Алгоритм:
    1. Генерируем случайные поля смещений dx, dy
    2. Сглаживаем их гауссовым фильтром (σ контролирует гладкость)
    3. Масштабируем смещения (α контролирует интенсивность)
    4. Применяем к координатам пикселей

    x' = x + α * smooth(random(-1,1))
    y' = y + α * smooth(random(-1,1))

    Параметры:
        alpha: интенсивность деформации (рекомендуется 10-50)
        sigma: гладкость деформации (рекомендуется 3-6)
    """

    def __init__(self, alpha: float = 34, sigma: float = 4):
        super().__init__(alpha=alpha, sigma=sigma)

    def _validate_params(self) -> None:
        if self.params['alpha'] < 0:
            raise ValueError("alpha должен быть >= 0")
        if self.params['sigma'] <= 0:
            raise ValueError("sigma должен быть > 0")

    @property
    def name(self) -> str:
        return "elastic_deformation"

    def _gaussian_kernel(self, size: int) -> np.ndarray:
        """Создание ядра Гаусса для сглаживания"""
        sigma = self.params['sigma']
        center = size // 2

        kernel = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))

        return kernel / kernel.sum()

    def _gaussian_filter(self, data: np.ndarray) -> np.ndarray:
        """Применение гауссова фильтра к полю смещений"""
        sigma = self.params['sigma']
        kernel_size = int(6 * sigma) | 1  # Нечётное число
        kernel = self._gaussian_kernel(kernel_size)
        pad = kernel_size // 2

        padded = np.pad(data, pad, mode='reflect')
        result = np.zeros_like(data)
        h, w = data.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+kernel_size, j:j+kernel_size]
                result[i, j] = np.sum(window * kernel)

        return result

    def _apply(self, data: np.ndarray) -> np.ndarray:
        alpha = self.params['alpha']
        h, w = data.shape[:2]

        # Генерация случайных полей смещений
        dx = np.random.uniform(-1, 1, (h, w))
        dy = np.random.uniform(-1, 1, (h, w))

        # Сглаживание полей
        dx = self._gaussian_filter(dx) * alpha
        dy = self._gaussian_filter(dy) * alpha

        # Создание сетки координат
        y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

        # Применение смещений
        new_x = np.clip(x_coords + dx, 0, w - 1)
        new_y = np.clip(y_coords + dy, 0, h - 1)

        # Билинейная интерполяция
        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._interpolate(data[:,:,c], new_x, new_y)
            return result
        else:
            return self._interpolate(data, new_x, new_y)

    def _interpolate(self, channel: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Билинейная интерполяция для новых координат"""
        h, w = channel.shape
        result = np.zeros_like(channel)

        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)

        x0 = np.clip(x0, 0, w - 1)
        y0 = np.clip(y0, 0, h - 1)

        dx = x - x0
        dy = y - y0

        # Билинейная интерполяция
        result = (
            channel[y0, x0] * (1 - dx) * (1 - dy) +
            channel[y0, x1] * dx * (1 - dy) +
            channel[y1, x0] * (1 - dx) * dy +
            channel[y1, x1] * dx * dy
        )

        return result
