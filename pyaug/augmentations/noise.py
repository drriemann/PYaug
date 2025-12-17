"""
Алгоритмы зашумления изображений (покомпонентный аддитивный шум)
"""

import numpy as np
from .base import Augmentation


class GaussianNoise(Augmentation):
    """
    Гауссов шум - нормальное распределение
    Имитирует тепловой шум сенсоров камеры
    I'(x,y) = I(x,y) + N(mean, std)
    """

    def __init__(self, mean: float = 0, std: float = 25):
        super().__init__(mean=mean, std=std)

    def _validate_params(self) -> None:
        if self.params['std'] < 0:
            raise ValueError("std должен быть >= 0")

    @property
    def name(self) -> str:
        return "gaussian_noise"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        mean = self.params['mean']
        std = self.params['std']

        noise = np.random.normal(mean, std, data.shape)
        noisy = data + noise

        return np.clip(noisy, 0, 255)


class RayleighNoise(Augmentation):
    """
    Шум Рэлея - характерен для SAR/радарных изображений
    Плотность: f(x) = (x/σ²) * exp(-x²/(2σ²)), x ≥ 0
    Среднее = σ * sqrt(π/2), Дисперсия = σ² * (4-π)/2
    """

    def __init__(self, scale: float = 30):
        super().__init__(scale=scale)

    def _validate_params(self) -> None:
        if self.params['scale'] <= 0:
            raise ValueError("scale должен быть > 0")

    @property
    def name(self) -> str:
        return "rayleigh_noise"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        scale = self.params['scale']

        # Генерация шума Рэлея
        noise = np.random.rayleigh(scale, data.shape)

        # Центрирование (вычитаем среднее для аддитивного шума)
        noise = noise - scale * np.sqrt(np.pi / 2)

        noisy = data + noise
        return np.clip(noisy, 0, 255)


class ExponentialNoise(Augmentation):
    """
    Экспоненциальный шум
    Плотность: f(x) = λ * exp(-λx), x ≥ 0
    Среднее = 1/λ
    """

    def __init__(self, scale: float = 25):
        super().__init__(scale=scale)

    def _validate_params(self) -> None:
        if self.params['scale'] <= 0:
            raise ValueError("scale должен быть > 0")

    @property
    def name(self) -> str:
        return "exponential_noise"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        scale = self.params['scale']

        # Генерация экспоненциального шума (scale = 1/λ)
        noise = np.random.exponential(scale, data.shape)

        # Центрирование для аддитивного шума
        noise = noise - scale

        noisy = data + noise
        return np.clip(noisy, 0, 255)
