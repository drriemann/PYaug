"""
Геометрические преобразования изображений (7 видов + дополнительные)
"""

import numpy as np
from typing import Tuple, Optional
from .base import Augmentation


class HorizontalFlip(Augmentation):
    """Отражение по горизонтали"""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "horizontal_flip"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        return np.flip(data, axis=1).copy()


class VerticalFlip(Augmentation):
    """Отражение по вертикали"""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "vertical_flip"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        return np.flip(data, axis=0).copy()


class Rotate90(Augmentation):
    """Поворот на 90° по часовой стрелке"""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "rotate_90"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) == 3:
            return np.rot90(data, k=-1, axes=(0, 1)).copy()
        return np.rot90(data, k=-1).copy()


class Rotate180(Augmentation):
    """Поворот на 180°"""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "rotate_180"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) == 3:
            return np.rot90(data, k=2, axes=(0, 1)).copy()
        return np.rot90(data, k=2).copy()


class Rotate270(Augmentation):
    """Поворот на 270° (или -90°)"""

    def __init__(self):
        super().__init__()

    @property
    def name(self) -> str:
        return "rotate_270"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        if len(data.shape) == 3:
            return np.rot90(data, k=1, axes=(0, 1)).copy()
        return np.rot90(data, k=1).copy()


class RandomRotation(Augmentation):
    """
    Произвольный поворот на угол с билинейной интерполяцией
    Использует отражение (reflect) для заполнения краёв вместо чёрного
    """

    def __init__(self, angle: Optional[float] = None,
                 angle_range: Tuple[float, float] = (-30, 30)):
        super().__init__(angle=angle, angle_range=angle_range)

    @property
    def name(self) -> str:
        return "random_rotation"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        angle = self.params['angle']
        if angle is None:
            min_a, max_a = self.params['angle_range']
            angle = np.random.uniform(min_a, max_a)

        h, w = data.shape[:2]
        center_y, center_x = h / 2, w / 2

        # Угол в радианах
        rad = np.deg2rad(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._rotate_channel(
                    data[:,:,c], cos_a, sin_a, center_x, center_y
                )
            return result
        else:
            return self._rotate_channel(data, cos_a, sin_a, center_x, center_y)

    def _reflect_coord(self, coord: float, size: int) -> float:
        """Отражение координаты при выходе за границы (reflect mode)"""
        if coord < 0:
            coord = -coord
        elif coord >= size:
            coord = 2 * size - coord - 2

        # Повторяем, если всё ещё за границами (для больших углов)
        while coord < 0 or coord >= size:
            if coord < 0:
                coord = -coord
            elif coord >= size:
                coord = 2 * size - coord - 2

        return max(0, min(coord, size - 1))

    def _rotate_channel(self, channel: np.ndarray, cos_a: float, sin_a: float,
                        cx: float, cy: float) -> np.ndarray:
        h, w = channel.shape
        result = np.zeros_like(channel)

        for i in range(h):
            for j in range(w):
                # Обратное преобразование: куда попадает (i, j) в исходном изображении
                y = i - cy
                x = j - cx

                src_x = cos_a * x + sin_a * y + cx
                src_y = -sin_a * x + cos_a * y + cy

                # Отражаем координаты при выходе за границы
                src_x = self._reflect_coord(src_x, w)
                src_y = self._reflect_coord(src_y, h)

                # Билинейная интерполяция
                x0, y0 = int(src_x), int(src_y)
                x1 = min(x0 + 1, w - 1)
                y1 = min(y0 + 1, h - 1)
                dx, dy = src_x - x0, src_y - y0

                result[i, j] = (
                    channel[y0, x0] * (1 - dx) * (1 - dy) +
                    channel[y0, x1] * dx * (1 - dy) +
                    channel[y1, x0] * (1 - dx) * dy +
                    channel[y1, x1] * dx * dy
                )

        return result


class Scale(Augmentation):
    """
    Масштабирование изображения (zoom in/out)
    """

    def __init__(self, scale_factor: Optional[float] = None,
                 scale_range: Tuple[float, float] = (0.8, 1.2)):
        super().__init__(scale_factor=scale_factor, scale_range=scale_range)

    def _validate_params(self) -> None:
        if self.params['scale_factor'] is not None:
            if self.params['scale_factor'] <= 0:
                raise ValueError("scale_factor должен быть > 0")

    @property
    def name(self) -> str:
        return "scale"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        scale = self.params['scale_factor']
        if scale is None:
            min_s, max_s = self.params['scale_range']
            scale = np.random.uniform(min_s, max_s)

        h, w = data.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)

        if len(data.shape) == 3:
            scaled = np.zeros((new_h, new_w, data.shape[2]), dtype=np.float32)
            for c in range(data.shape[2]):
                scaled[:,:,c] = self._resize_channel(data[:,:,c], new_h, new_w)
        else:
            scaled = self._resize_channel(data, new_h, new_w)

        # Обрезка или паддинг до оригинального размера
        return self._fit_to_size(scaled, h, w)

    def _resize_channel(self, channel: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
        h, w = channel.shape
        result = np.zeros((new_h, new_w), dtype=np.float32)

        for i in range(new_h):
            for j in range(new_w):
                src_y = i * h / new_h
                src_x = j * w / new_w

                y0, x0 = int(src_y), int(src_x)
                y1 = min(y0 + 1, h - 1)
                x1 = min(x0 + 1, w - 1)
                dy, dx = src_y - y0, src_x - x0

                result[i, j] = (
                    channel[y0, x0] * (1 - dx) * (1 - dy) +
                    channel[y0, x1] * dx * (1 - dy) +
                    channel[y1, x0] * (1 - dx) * dy +
                    channel[y1, x1] * dx * dy
                )

        return result

    def _fit_to_size(self, data: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        h, w = data.shape[:2]

        if len(data.shape) == 3:
            result = np.zeros((target_h, target_w, data.shape[2]), dtype=np.float32)
        else:
            result = np.zeros((target_h, target_w), dtype=np.float32)

        # Центрирование
        start_y = (target_h - h) // 2
        start_x = (target_w - w) // 2

        # Определяем области копирования
        src_y_start = max(0, -start_y)
        src_x_start = max(0, -start_x)
        dst_y_start = max(0, start_y)
        dst_x_start = max(0, start_x)

        copy_h = min(h - src_y_start, target_h - dst_y_start)
        copy_w = min(w - src_x_start, target_w - dst_x_start)

        if len(data.shape) == 3:
            result[dst_y_start:dst_y_start+copy_h,
                   dst_x_start:dst_x_start+copy_w, :] = \
                data[src_y_start:src_y_start+copy_h,
                     src_x_start:src_x_start+copy_w, :]
        else:
            result[dst_y_start:dst_y_start+copy_h,
                   dst_x_start:dst_x_start+copy_w] = \
                data[src_y_start:src_y_start+copy_h,
                     src_x_start:src_x_start+copy_w]

        return result


class Translate(Augmentation):
    """
    Сдвиг изображения
    """

    def __init__(self, dx: Optional[int] = None, dy: Optional[int] = None,
                 shift_range: Tuple[int, int] = (-10, 10)):
        super().__init__(dx=dx, dy=dy, shift_range=shift_range)

    @property
    def name(self) -> str:
        return "translate"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        dx = self.params['dx']
        dy = self.params['dy']
        min_s, max_s = self.params['shift_range']

        if dx is None:
            dx = np.random.randint(min_s, max_s + 1)
        if dy is None:
            dy = np.random.randint(min_s, max_s + 1)

        h, w = data.shape[:2]

        if len(data.shape) == 3:
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._shift_channel(data[:,:,c], dx, dy)
            return result
        else:
            return self._shift_channel(data, dx, dy)

    def _shift_channel(self, channel: np.ndarray, dx: int, dy: int) -> np.ndarray:
        result = np.zeros_like(channel)
        h, w = channel.shape

        # Вычисляем области
        src_x_start = max(0, -dx)
        src_y_start = max(0, -dy)
        dst_x_start = max(0, dx)
        dst_y_start = max(0, dy)

        copy_w = w - abs(dx)
        copy_h = h - abs(dy)

        if copy_w > 0 and copy_h > 0:
            result[dst_y_start:dst_y_start+copy_h,
                   dst_x_start:dst_x_start+copy_w] = \
                channel[src_y_start:src_y_start+copy_h,
                        src_x_start:src_x_start+copy_w]

        return result


class RandomCrop(Augmentation):
    """
    Случайная обрезка с последующим ресайзом до оригинального размера
    """

    def __init__(self, crop_ratio: Optional[float] = None,
                 ratio_range: Tuple[float, float] = (0.7, 0.95)):
        super().__init__(crop_ratio=crop_ratio, ratio_range=ratio_range)

    def _validate_params(self) -> None:
        if self.params['crop_ratio'] is not None:
            if not 0 < self.params['crop_ratio'] <= 1:
                raise ValueError("crop_ratio должен быть в (0, 1]")

    @property
    def name(self) -> str:
        return "random_crop"

    def _apply(self, data: np.ndarray) -> np.ndarray:
        ratio = self.params['crop_ratio']
        if ratio is None:
            min_r, max_r = self.params['ratio_range']
            ratio = np.random.uniform(min_r, max_r)

        h, w = data.shape[:2]
        crop_h, crop_w = int(h * ratio), int(w * ratio)

        # Случайное смещение
        y_start = np.random.randint(0, h - crop_h + 1)
        x_start = np.random.randint(0, w - crop_w + 1)

        # Обрезка
        if len(data.shape) == 3:
            cropped = data[y_start:y_start+crop_h, x_start:x_start+crop_w, :]
            result = np.zeros_like(data)
            for c in range(data.shape[2]):
                result[:,:,c] = self._resize_channel(cropped[:,:,c], h, w)
            return result
        else:
            cropped = data[y_start:y_start+crop_h, x_start:x_start+crop_w]
            return self._resize_channel(cropped, h, w)

    def _resize_channel(self, channel: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
        h, w = channel.shape
        result = np.zeros((new_h, new_w), dtype=np.float32)

        for i in range(new_h):
            for j in range(new_w):
                src_y = i * h / new_h
                src_x = j * w / new_w

                y0, x0 = int(src_y), int(src_x)
                y1 = min(y0 + 1, h - 1)
                x1 = min(x0 + 1, w - 1)
                dy, dx = src_y - y0, src_x - x0

                result[i, j] = (
                    channel[y0, x0] * (1 - dx) * (1 - dy) +
                    channel[y0, x1] * dx * (1 - dy) +
                    channel[y1, x0] * (1 - dx) * dy +
                    channel[y1, x1] * dx * dy
                )

        return result
