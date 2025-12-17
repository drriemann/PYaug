"""
Главный класс-аугментатор для пакетной обработки датасета
"""

import os
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

from ..core.image import Image, ImageFactory, RGBImage
from ..core.dataset import Dataset
from ..augmentations import *


@dataclass
class AugmentationConfig:
    """Конфигурация аугментации"""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)
    probability: float = 1.0


class Augmentor:
    """
    Главный класс для аугментации датасета

    Поддерживает:
    - Пакетную обработку
    - Разделение train/val/test
    - Логирование
    - Конфигурацию через словари
    """

    # Реестр доступных аугментаций
    AUGMENTATION_REGISTRY = {
        'gaussian_noise': GaussianNoise,
        'rayleigh_noise': RayleighNoise,
        'exponential_noise': ExponentialNoise,
        'mean_filter': MeanFilter,
        'gaussian_filter': GaussianFilter,
        'median_filter': MedianFilter,
        'histogram_equalization': HistogramEqualization,
        'statistical_color_correction': StatisticalColorCorrection,
        'yiq_transform': YIQTransform,
        'grayscale': GrayscaleTransform,
        'binary': BinaryTransform,
        'colorization': Colorization,
        'sobel': SobelOperator,
        'prewitt': PrewittOperator,
        'unsharp_masking': UnsharpMasking,
        'patch_mixing': PatchMixing,
        'horizontal_flip': HorizontalFlip,
        'vertical_flip': VerticalFlip,
        'rotate_90': Rotate90,
        'rotate_180': Rotate180,
        'rotate_270': Rotate270,
        'random_rotation': RandomRotation,
        'scale': Scale,
        'translate': Translate,
        'random_crop': RandomCrop,
        'elastic_deformation': ElasticDeformation,
    }

    def __init__(self, dataset_path: str):
        self.dataset = Dataset(dataset_path)
        self.augmentations: List[AugmentationConfig] = []
        self.logger = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        logger = logging.getLogger('Augmentor')
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            ))
            logger.addHandler(handler)
        return logger

    def add_augmentation(self, name: str, params: Dict[str, Any] = None,
                         probability: float = 1.0) -> 'Augmentor':
        """Добавление аугментации в pipeline"""
        if name not in self.AUGMENTATION_REGISTRY:
            raise ValueError(f"Неизвестная аугментация: {name}")

        self.augmentations.append(AugmentationConfig(
            name=name,
            params=params or {},
            probability=probability
        ))
        return self

    def clear_augmentations(self) -> None:
        self.augmentations.clear()

    def _create_augmentation(self, config: AugmentationConfig) -> Augmentation:
        """Создание экземпляра аугментации по конфигурации"""
        cls = self.AUGMENTATION_REGISTRY[config.name]
        return cls(**config.params)

    def apply_single(self, image: Image) -> Image:
        """Применение pipeline к одному изображению"""
        result = image
        for config in self.augmentations:
            if random.random() < config.probability:
                aug = self._create_augmentation(config)
                result = aug.apply(result)
        return result

    def preview(self, class_name: str, index: int = 0) -> Tuple[Image, Image]:
        """Предпросмотр аугментации: возвращает (оригинал, результат)"""
        original, _ = self.dataset.get_image(class_name, index)
        augmented = self.apply_single(original)
        return original, augmented

    def augment_dataset(self, output_path: str,
                        train_ratio: float = 0.7,
                        val_ratio: float = 0.15,
                        test_ratio: float = 0.15,
                        augmentation_factor: int = 2,
                        apply_to_splits: List[str] = None) -> Dict[str, int]:
        """
        Аугментация всего датасета с разделением на train/val/test

        Args:
            output_path: путь для сохранения результата
            train_ratio: доля train выборки
            val_ratio: доля validation выборки
            test_ratio: доля test выборки
            augmentation_factor: во сколько раз увеличить каждый сплит
            apply_to_splits: к каким сплитам применять аугментацию ['train', 'val', 'test']

        Returns:
            Статистика обработки
        """
        if apply_to_splits is None:
            apply_to_splits = ['train']

        output_dir = Path(output_path)
        splits = self.dataset.split(train_ratio, val_ratio, test_ratio)

        stats = {'train': 0, 'val': 0, 'test': 0}

        for split_name in ['train', 'val', 'test']:
            split_dir = output_dir / split_name

            for class_name, paths in splits[split_name].items():
                class_dir = split_dir / class_name
                class_dir.mkdir(parents=True, exist_ok=True)

                counter = 0
                for path in paths:
                    img = ImageFactory.from_file(str(path))

                    # Сохраняем оригинал
                    save_path = class_dir / f"{class_name}_{counter}.jpg"
                    ImageFactory.save(img, str(save_path))
                    counter += 1
                    stats[split_name] += 1

                    # Аугментированные копии
                    if split_name in apply_to_splits:
                        for _ in range(augmentation_factor - 1):
                            augmented = self.apply_single(img)
                            save_path = class_dir / f"{class_name}_{counter}.jpg"
                            ImageFactory.save(augmented, str(save_path))
                            counter += 1
                            stats[split_name] += 1

                self.logger.info(
                    f"{split_name}/{class_name}: сохранено {counter} изображений"
                )

        self.logger.info(f"Аугментация завершена. Статистика: {stats}")
        return stats

    def get_available_augmentations(self) -> List[Dict[str, Any]]:
        """Получение списка доступных аугментаций с описаниями"""
        descriptions = {
            'gaussian_noise': {
                'name': 'Гауссов шум',
                'description': 'Аддитивный шум с нормальным распределением',
                'params': {'mean': 0, 'std': 25}
            },
            'rayleigh_noise': {
                'name': 'Шум Рэлея',
                'description': 'Характерен для радарных/SAR изображений',
                'params': {'scale': 30}
            },
            'exponential_noise': {
                'name': 'Экспоненциальный шум',
                'description': 'Модель импульсного шума',
                'params': {'scale': 25}
            },
            'mean_filter': {
                'name': 'Усредняющий фильтр',
                'description': 'Простое сглаживание',
                'params': {'kernel_size': 3}
            },
            'gaussian_filter': {
                'name': 'Фильтр Гаусса',
                'description': 'Взвешенное сглаживание',
                'params': {'kernel_size': 5, 'sigma': 1.0}
            },
            'median_filter': {
                'name': 'Медианный фильтр',
                'description': 'Нелинейный фильтр, устойчив к выбросам',
                'params': {'kernel_size': 3}
            },
            'histogram_equalization': {
                'name': 'Эквализация гистограммы',
                'description': 'Повышение контраста',
                'params': {}
            },
            'statistical_color_correction': {
                'name': 'Статистическая цветокоррекция',
                'description': 'Перенос статистик изображения',
                'params': {'target_mean': 128, 'target_std': 50}
            },
            'yiq_transform': {
                'name': 'YIQ преобразование',
                'description': 'Модификация яркости и цветности',
                'params': {'y_factor': 1.0, 'i_factor': 1.0, 'q_factor': 1.0, 'y_offset': 0}
            },
            'grayscale': {
                'name': 'Преобразование в grayscale',
                'description': 'RGB -> оттенки серого',
                'params': {}
            },
            'binary': {
                'name': 'Бинаризация',
                'description': 'Преобразование в черно-белое',
                'params': {'threshold': None, 'use_otsu': True}
            },
            'sobel': {
                'name': 'Оператор Собеля',
                'description': 'Выделение границ',
                'params': {'output': 'magnitude', 'blend': 0.5}
            },
            'prewitt': {
                'name': 'Оператор Превитта',
                'description': 'Выделение границ',
                'params': {'output': 'magnitude', 'blend': 0.5}
            },
            'unsharp_masking': {
                'name': 'Нерезкое маскирование',
                'description': 'Повышение резкости',
                'params': {'amount': 1.5, 'kernel_size': 5, 'sigma': 1.0}
            },
            'patch_mixing': {
                'name': 'Смешение патчей',
                'description': 'Смешивание участков двух изображений',
                'params': {'alpha': 0.5, 'mode': 'random', 'num_patches': 4}
            },
            'horizontal_flip': {
                'name': 'Горизонтальное отражение',
                'description': 'Зеркальное отражение по горизонтали',
                'params': {}
            },
            'vertical_flip': {
                'name': 'Вертикальное отражение',
                'description': 'Зеркальное отражение по вертикали',
                'params': {}
            },
            'rotate_90': {
                'name': 'Поворот 90°',
                'description': 'Поворот по часовой стрелке',
                'params': {}
            },
            'rotate_180': {
                'name': 'Поворот 180°',
                'description': 'Поворот на 180 градусов',
                'params': {}
            },
            'rotate_270': {
                'name': 'Поворот 270°',
                'description': 'Поворот против часовой стрелки',
                'params': {}
            },
            'random_rotation': {
                'name': 'Произвольный поворот',
                'description': 'Поворот на случайный угол',
                'params': {'angle_range': [-30, 30]}
            },
            'scale': {
                'name': 'Масштабирование',
                'description': 'Увеличение/уменьшение',
                'params': {'scale_range': [0.8, 1.2]}
            },
            'translate': {
                'name': 'Сдвиг',
                'description': 'Смещение изображения',
                'params': {'shift_range': [-10, 10]}
            },
            'random_crop': {
                'name': 'Случайная обрезка',
                'description': 'Обрезка с ресайзом',
                'params': {'ratio_range': [0.7, 0.95]}
            },
            'elastic_deformation': {
                'name': 'Упругая деформация',
                'description': 'Эластичное искажение изображения',
                'params': {'alpha': 34, 'sigma': 4}
            },
        }

        return [
            {'key': key, **descriptions.get(key, {'name': key, 'description': '', 'params': {}})}
            for key in self.AUGMENTATION_REGISTRY.keys()
        ]
