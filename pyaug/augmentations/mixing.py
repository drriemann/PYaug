"""
Смешение изображений (замещение патчей)
Линейное смешивание участков двух изображений одного класса
"""

import numpy as np
from typing import Tuple, Optional
from .base import Augmentation


class PatchMixing(Augmentation):
    """
    Смешение патчей двух изображений !!! альфа за прозрачность оригинала отвечает !!!
    I'(x,y) = α * I1(x,y) + (1-α) * I2(x,y) для выбранного патча

    Режимы локализации:
    - random: случайные координаты и размеры патчей
    - checkerboard: шахматный порядок
    """

    def __init__(self, alpha: float = 0.5, mode: str = 'random',
                 patch_size_range: Tuple[int, int] = (8, 24),
                 num_patches: int = 4, checker_size: int = 16):
        super().__init__(
            alpha=alpha, mode=mode,
            patch_size_range=patch_size_range,
            num_patches=num_patches,
            checker_size=checker_size
        )
        self._second_image: Optional[np.ndarray] = None

    def _validate_params(self) -> None:
        alpha = self.params['alpha']
        if not 0 <= alpha <= 1:
            raise ValueError("alpha должен быть в диапазоне [0, 1]")

        mode = self.params['mode']
        if mode not in ['random', 'checkerboard']:
            raise ValueError("mode должен быть 'random' или 'checkerboard'")

    @property
    def name(self) -> str:
        return "patch_mixing"

    def set_second_image(self, image: np.ndarray) -> None:
        """Установка второго изображения для смешивания"""
        self._second_image = image.astype(np.float32)

    def _apply(self, data: np.ndarray) -> np.ndarray:
        # Если второе изображение не установлено, создаём вариацию из первого
        # (отражённая версия для создания визуального разнообразия)
        if self._second_image is None:
            axis = np.random.choice([0, 1])  # Случайное отражение по горизонтали или вертикали
            self._second_image = np.flip(data, axis=axis).copy().astype(np.float32)

        mode = self.params['mode']

        if mode == 'random':
            return self._apply_random_patches(data)
        else:
            return self._apply_checkerboard(data)

    def _apply_random_patches(self, data: np.ndarray) -> np.ndarray:
        result = data.copy()
        alpha = self.params['alpha']
        min_size, max_size = self.params['patch_size_range']
        num_patches = self.params['num_patches']

        h, w = data.shape[:2]

        for _ in range(num_patches):
            # Случайный размер патча
            ph = np.random.randint(min_size, min(max_size + 1, h))
            pw = np.random.randint(min_size, min(max_size + 1, w))

            # Случайная позиция
            py = np.random.randint(0, h - ph + 1)
            px = np.random.randint(0, w - pw + 1)

            # Смешивание
            if len(data.shape) == 3:
                result[py:py+ph, px:px+pw, :] = (
                    alpha * data[py:py+ph, px:px+pw, :] +
                    (1 - alpha) * self._second_image[py:py+ph, px:px+pw, :]
                )
            else:
                result[py:py+ph, px:px+pw] = (
                    alpha * data[py:py+ph, px:px+pw] +
                    (1 - alpha) * self._second_image[py:py+ph, px:px+pw]
                )

        return np.clip(result, 0, 255)

    def _apply_checkerboard(self, data: np.ndarray) -> np.ndarray:
        result = data.copy()
        alpha = self.params['alpha']
        checker_size = self.params['checker_size']

        h, w = data.shape[:2]

        for i in range(0, h, checker_size):
            for j in range(0, w, checker_size):
                # Определяем цвет "клетки" шахматной доски
                is_second = ((i // checker_size) + (j // checker_size)) % 2 == 1

                if is_second:
                    end_i = min(i + checker_size, h)
                    end_j = min(j + checker_size, w)

                    if len(data.shape) == 3:
                        result[i:end_i, j:end_j, :] = (
                            alpha * data[i:end_i, j:end_j, :] +
                            (1 - alpha) * self._second_image[i:end_i, j:end_j, :]
                        )
                    else:
                        result[i:end_i, j:end_j] = (
                            alpha * data[i:end_i, j:end_j] +
                            (1 - alpha) * self._second_image[i:end_i, j:end_j]
                        )

        return np.clip(result, 0, 255)
