"""
Класс для работы с датасетом изображений
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from .image import Image, ImageFactory


class Dataset:
    """Менеджер датасета с поддержкой классов"""

    def __init__(self, root_path: str):
        self.root_path = Path(root_path)
        self._classes: Dict[str, List[Path]] = {}
        self._load_structure()

    def _load_structure(self) -> None:
        """Сканирование структуры директорий"""
        if not self.root_path.exists():
            raise FileNotFoundError(f"Путь не существует: {self.root_path}")

        for class_dir in self.root_path.iterdir():
            if class_dir.is_dir():
                images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
                if images:
                    self._classes[class_dir.name] = sorted(images)

    @property
    def classes(self) -> List[str]:
        return list(self._classes.keys())

    @property
    def num_classes(self) -> int:
        return len(self._classes)

    def get_class_size(self, class_name: str) -> int:
        return len(self._classes.get(class_name, []))

    def get_total_size(self) -> int:
        return sum(len(imgs) for imgs in self._classes.values())

    def get_image_paths(self, class_name: str) -> List[Path]:
        return self._classes.get(class_name, [])

    def get_random_image(self, class_name: str) -> Tuple[Image, Path]:
        """Получить случайное изображение из класса"""
        paths = self._classes.get(class_name, [])
        if not paths:
            raise ValueError(f"Класс не найден: {class_name}")
        path = random.choice(paths)
        return ImageFactory.from_file(str(path)), path

    def get_image(self, class_name: str, index: int) -> Tuple[Image, Path]:
        """Получить изображение по индексу"""
        paths = self._classes.get(class_name, [])
        if not paths or index >= len(paths):
            raise IndexError(f"Индекс вне диапазона: {index}")
        path = paths[index]
        return ImageFactory.from_file(str(path)), path

    def split(self, train_ratio: float = 0.7, val_ratio: float = 0.15,
              test_ratio: float = 0.15, shuffle: bool = True) -> Dict[str, Dict[str, List[Path]]]:
        """
        Разделение датасета на train/val/test
        Возвращает словарь: {'train': {class: [paths]}, 'val': {...}, 'test': {...}}
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 0.001:
            raise ValueError("Сумма пропорций должна равняться 1.0")

        result = {'train': {}, 'val': {}, 'test': {}}

        for class_name, paths in self._classes.items():
            paths_copy = paths.copy()
            if shuffle:
                random.shuffle(paths_copy)

            n = len(paths_copy)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            result['train'][class_name] = paths_copy[:train_end]
            result['val'][class_name] = paths_copy[train_end:val_end]
            result['test'][class_name] = paths_copy[val_end:]

        return result

    def get_statistics(self) -> Dict:
        """Статистика датасета"""
        stats = {
            'total_images': self.get_total_size(),
            'num_classes': self.num_classes,
            'classes': {}
        }
        for cls in self.classes:
            stats['classes'][cls] = self.get_class_size(cls)
        return stats
