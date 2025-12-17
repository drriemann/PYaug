"""
Градиентные операторы и нерезкое маскирование
Sobel, Prewitt, Unsharp Masking
"""

import numpy as np
from .base import Augmentation


class SobelOperator(Augmentation):
    """
    Оператор Собеля для выделения границ
    Возвращает модуль градиента или отдельные компоненты Gx, Gy
    """

    def __init__(self, output: str = 'magnitude', blend: float = 0.5):
        """
        output: 'magnitude', 'gx', 'gy', 'both'
        blend: коэффициент смешивания с оригиналом (0-1)
        """
        super().__init__(output=output, blend=blend)

    @property
    def name(self) -> str:
        return "sobel"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        # Ядра Собеля
        sobel_x = np.array([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=np.float32)
        sobel_y = np.array([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=np.float32)

        if len(data.shape) == 3:
            # Преобразуем в grayscale для градиента
            gray = 0.114 * data[:,:,0] + 0.587 * data[:,:,1] + 0.299 * data[:,:,2]
        else:
            gray = data

        gx = self._convolve(gray, sobel_x)
        gy = self._convolve(gray, sobel_y)

        output_type = self.params['output']
        blend = self.params['blend']

        if output_type == 'gx':
            gradient = np.abs(gx)
        elif output_type == 'gy':
            gradient = np.abs(gy)
        elif output_type == 'both':
            gradient = np.abs(gx) + np.abs(gy)
        else:  # magnitude
            gradient = np.sqrt(gx**2 + gy**2)

        # Нормализация
        gradient = np.clip(gradient, 0, 255)

        # Смешивание с оригиналом
        if len(data.shape) == 3:
            result = data.copy()
            for c in range(3):
                result[:,:,c] = blend * gradient + (1 - blend) * data[:,:,c]
            return np.clip(result, 0, 255)
        else:
            return blend * gradient + (1 - blend) * data

    def _convolve(self, img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        padded = np.pad(img, 1, mode='reflect')
        result = np.zeros_like(img)
        h, w = img.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+3, j:j+3]
                result[i, j] = np.sum(window * kernel)

        return result


class PrewittOperator(Augmentation):
    """
    Оператор Превитта для выделения границ
    Аналогичен Собелю, но с равными весами
    """

    def __init__(self, output: str = 'magnitude', blend: float = 0.5):
        super().__init__(output=output, blend=blend)

    @property
    def name(self) -> str:
        return "prewitt"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        # Ядра Превитта
        prewitt_x = np.array([[-1, 0, 1],
                             [-1, 0, 1],
                             [-1, 0, 1]], dtype=np.float32)
        prewitt_y = np.array([[-1, -1, -1],
                             [0, 0, 0],
                             [1, 1, 1]], dtype=np.float32)

        if len(data.shape) == 3:
            gray = 0.114 * data[:,:,0] + 0.587 * data[:,:,1] + 0.299 * data[:,:,2]
        else:
            gray = data

        gx = self._convolve(gray, prewitt_x)
        gy = self._convolve(gray, prewitt_y)

        output_type = self.params['output']
        blend = self.params['blend']

        if output_type == 'gx':
            gradient = np.abs(gx)
        elif output_type == 'gy':
            gradient = np.abs(gy)
        elif output_type == 'both':
            gradient = np.abs(gx) + np.abs(gy)
        else:
            gradient = np.sqrt(gx**2 + gy**2)

        gradient = np.clip(gradient, 0, 255)

        if len(data.shape) == 3:
            result = data.copy()
            for c in range(3):
                result[:,:,c] = blend * gradient + (1 - blend) * data[:,:,c]
            return np.clip(result, 0, 255)
        else:
            return blend * gradient + (1 - blend) * data

    def _convolve(self, img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        padded = np.pad(img, 1, mode='reflect')
        result = np.zeros_like(img)
        h, w = img.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+3, j:j+3]
                result[i, j] = np.sum(window * kernel)

        return result


class UnsharpMasking(Augmentation):
    """
    Нерезкое маскирование - повышение резкости
    I_sharp = I + k * (I - blur(I))
    """

    def __init__(self, amount: float = 1.5, kernel_size: int = 5, sigma: float = 1.0):
        super().__init__(amount=amount, kernel_size=kernel_size, sigma=sigma)

    @property
    def name(self) -> str:
        return "unsharp_masking"

    def _gaussian_kernel(self) -> np.ndarray:
        ks = self.params['kernel_size']
        sigma = self.params['sigma']
        center = ks // 2

        kernel = np.zeros((ks, ks))
        for i in range(ks):
            for j in range(ks):
                x, y = i - center, j - center
                kernel[i, j] = np.exp(-(x*x + y*y) / (2 * sigma * sigma))

        return kernel / kernel.sum()

    def _blur(self, channel: np.ndarray) -> np.ndarray:
        kernel = self._gaussian_kernel()
        ks = self.params['kernel_size']
        pad = ks // 2

        padded = np.pad(channel, pad, mode='reflect')
        result = np.zeros_like(channel)
        h, w = channel.shape

        for i in range(h):
            for j in range(w):
                window = padded[i:i+ks, j:j+ks]
                result[i, j] = np.sum(window * kernel)

        return result

    def _apply(self, data: np.ndarray) -> np.ndarray:
        amount = self.params['amount']

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                blurred = self._blur(data[:,:,c])
                # I_sharp = I + amount * (I - blur(I))
                result[:,:,c] = data[:,:,c] + amount * (data[:,:,c] - blurred)
            return np.clip(result, 0, 255)
        else:
            blurred = self._blur(data)
            result = data + amount * (data - blurred)
            return np.clip(result, 0, 255)
