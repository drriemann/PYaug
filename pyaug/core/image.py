"""
Иерархия классов изображений с применением паттерна Абстрактная Фабрика
"""

import numpy as np
import cv2
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class Image(ABC):
    """Абстрактный базовый класс изображения"""

    def __init__(self, data: np.ndarray):
        self._data = data.astype(np.float32)
        self._validate()

    @abstractmethod
    def _validate(self) -> None:
        """Валидация данных изображения"""
        pass

    @property
    def data(self) -> np.ndarray:
        return self._data

    @data.setter
    def data(self, value: np.ndarray):
        self._data = value.astype(np.float32)
        self._validate()

    @property
    def shape(self) -> Tuple:
        return self._data.shape

    @property
    def height(self) -> int:
        return self._data.shape[0]

    @property
    def width(self) -> int:
        return self._data.shape[1]

    def copy(self) -> 'Image':
        return self.__class__(self._data.copy())

    def to_uint8(self) -> np.ndarray:
        """Конвертация в uint8 для сохранения/отображения"""
        return np.clip(self._data, 0, 255).astype(np.uint8)

    @abstractmethod
    def to_rgb(self) -> 'RGBImage':
        pass

    @abstractmethod
    def to_gray(self) -> 'GrayImage':
        pass


class RGBImage(Image):
    """Цветное RGB изображение"""

    def _validate(self) -> None:
        if len(self._data.shape) != 3 or self._data.shape[2] != 3:
            raise ValueError("RGB изображение должно иметь 3 канала")

    @property
    def channels(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._data[:,:,0], self._data[:,:,1], self._data[:,:,2]

    def to_rgb(self) -> 'RGBImage':
        return self.copy()

    def to_gray(self) -> 'GrayImage':
        # Формула ITU-R BT.601
        gray = 0.299 * self._data[:,:,2] + 0.587 * self._data[:,:,1] + 0.114 * self._data[:,:,0]
        return GrayImage(gray)

    def to_binary(self, threshold: Optional[float] = None) -> 'BinaryImage':
        gray = self.to_gray()
        return gray.to_binary(threshold)

    def to_yiq(self) -> np.ndarray:
        """Преобразование RGB -> YIQ"""
        r, g, b = self._data[:,:,2], self._data[:,:,1], self._data[:,:,0]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        i = 0.596 * r - 0.274 * g - 0.322 * b
        q = 0.211 * r - 0.523 * g + 0.312 * b
        return np.stack([y, i, q], axis=-1)

    @staticmethod
    def from_yiq(yiq: np.ndarray) -> 'RGBImage':
        """Преобразование YIQ -> RGB"""
        y, i, q = yiq[:,:,0], yiq[:,:,1], yiq[:,:,2]
        r = y + 0.956 * i + 0.621 * q
        g = y - 0.272 * i - 0.647 * q
        b = y - 1.106 * i + 1.703 * q
        rgb = np.stack([b, g, r], axis=-1)
        return RGBImage(np.clip(rgb, 0, 255))


class GrayImage(Image):
    """Монохромное изображение"""

    def _validate(self) -> None:
        if len(self._data.shape) != 2:
            if len(self._data.shape) == 3 and self._data.shape[2] == 1:
                self._data = self._data[:,:,0]
            else:
                raise ValueError("Gray изображение должно быть 2D")

    def to_rgb(self) -> 'RGBImage':
        rgb = np.stack([self._data, self._data, self._data], axis=-1)
        return RGBImage(rgb)

    def to_gray(self) -> 'GrayImage':
        return self.copy()

    def to_binary(self, threshold: Optional[float] = None) -> 'BinaryImage':
        if threshold is None:
            # Метод Оцу
            uint8_data = self.to_uint8()
            threshold, _ = cv2.threshold(uint8_data, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = np.where(self._data > threshold, 255.0, 0.0)
        return BinaryImage(binary)


class BinaryImage(Image):
    """Бинарное изображение"""

    def _validate(self) -> None:
        if len(self._data.shape) != 2:
            if len(self._data.shape) == 3 and self._data.shape[2] == 1:
                self._data = self._data[:,:,0]
            else:
                raise ValueError("Binary изображение должно быть 2D")
        unique = np.unique(self._data)
        if not all(v in [0, 255] for v in unique):
            self._data = np.where(self._data > 127, 255.0, 0.0)

    def to_rgb(self) -> 'RGBImage':
        rgb = np.stack([self._data, self._data, self._data], axis=-1)
        return RGBImage(rgb)

    def to_gray(self) -> 'GrayImage':
        return GrayImage(self._data.copy())


class ImageFactory:
    """Абстрактная фабрика для создания изображений"""

    @staticmethod
    def from_file(path: str) -> Image:
        """Загрузка изображения из файла"""
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Не удалось загрузить: {path}")

        if len(img.shape) == 3 and img.shape[2] == 3:
            return RGBImage(img)
        elif len(img.shape) == 2:
            return GrayImage(img)
        else:
            raise ValueError(f"Неподдерживаемый формат: {img.shape}")

    @staticmethod
    def from_array(data: np.ndarray, image_type: str = 'auto') -> Image:
        """Создание изображения из numpy массива"""
        if image_type == 'auto':
            if len(data.shape) == 3 and data.shape[2] == 3:
                return RGBImage(data)
            elif len(data.shape) == 2:
                unique = np.unique(data)
                if len(unique) <= 2 and all(v in [0, 255, 0.0, 255.0] for v in unique):
                    return BinaryImage(data)
                return GrayImage(data)
        elif image_type == 'rgb':
            return RGBImage(data)
        elif image_type == 'gray':
            return GrayImage(data)
        elif image_type == 'binary':
            return BinaryImage(data)
        raise ValueError(f"Неизвестный тип: {image_type}")

    @staticmethod
    def save(image: Image, path: str) -> None:
        """Сохранение изображения в файл"""
        cv2.imwrite(path, image.to_uint8())
