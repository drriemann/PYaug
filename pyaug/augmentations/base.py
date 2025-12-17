"""
Базовые классы для аугментаций с применением паттерна Стратегия
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np
from ..core.image import Image, ImageFactory


class Augmentation(ABC):
    """Абстрактный базовый класс аугментации (Шаблонный метод)"""

    def __init__(self, **params):
        self.params = params
        self._validate_params()

    def _validate_params(self) -> None:
        """Переопределяется в наследниках для валидации параметров"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Название аугментации"""
        pass

    @abstractmethod
    def _apply(self, data: np.ndarray) -> np.ndarray:
        """Основная логика аугментации"""
        pass

    def apply(self, image: Image) -> Image:
        """Шаблонный метод применения аугментации"""
        data = image.data.copy()
        result = self._apply(data)
        return ImageFactory.from_array(result)

    def get_params(self) -> Dict[str, Any]:
        return self.params.copy()


class AugmentationStrategy:
    """
    Паттерн Стратегия для выбора и применения аугментаций
    """

    def __init__(self):
        self._augmentations: list[Augmentation] = []

    def add(self, augmentation: Augmentation) -> 'AugmentationStrategy':
        self._augmentations.append(augmentation)
        return self

    def clear(self) -> None:
        self._augmentations.clear()

    def apply(self, image: Image) -> Image:
        """Последовательное применение всех аугментаций"""
        result = image
        for aug in self._augmentations:
            result = aug.apply(result)
        return result

    def apply_random(self, image: Image, n: int = 1) -> Image:
        """Применение n случайных аугментаций"""
        import random
        if not self._augmentations:
            return image

        selected = random.sample(
            self._augmentations,
            min(n, len(self._augmentations))
        )
        result = image
        for aug in selected:
            result = aug.apply(result)
        return result
