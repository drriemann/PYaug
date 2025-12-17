"""
Flask API для веб-интерфейса аугментации изображений
"""

import os
import io
import base64
import json
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pyaug.core.image import ImageFactory, RGBImage
from pyaug.core.dataset import Dataset
from pyaug.pipeline.augmentor import Augmentor


def create_app(dataset_path: str = None):
    app = Flask(__name__, static_folder='../frontend', static_url_path='')
    CORS(app)

    # Состояние приложения
    state = {
        'dataset_path': dataset_path,
        'augmentor': None,
        'dataset': None
    }

    def get_augmentor():
        if state['augmentor'] is None and state['dataset_path']:
            state['augmentor'] = Augmentor(state['dataset_path'])
            state['dataset'] = state['augmentor'].dataset
        return state['augmentor']

    def image_to_base64(img_data: np.ndarray) -> str:
        """Конвертация numpy массива в base64 для отправки на фронтенд"""
        if len(img_data.shape) == 2:
            img_data = cv2.cvtColor(img_data.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        _, buffer = cv2.imencode('.jpg', img_data.astype(np.uint8))
        return base64.b64encode(buffer).decode('utf-8')

    @app.route('/')
    def index():
        return send_from_directory(app.static_folder, 'index.html')

    @app.route('/api/dataset/set', methods=['POST'])
    def set_dataset():
        """Установка пути к датасету"""
        data = request.json
        path = data.get('path', '')

        if not os.path.exists(path):
            return jsonify({'error': 'Путь не существует'}), 400

        state['dataset_path'] = path
        state['augmentor'] = Augmentor(path)
        state['dataset'] = state['augmentor'].dataset

        return jsonify({
            'success': True,
            'stats': state['dataset'].get_statistics()
        })

    @app.route('/api/dataset/info', methods=['GET'])
    def get_dataset_info():
        """Информация о датасете"""
        augmentor = get_augmentor()
        if augmentor is None:
            return jsonify({'error': 'Датасет не загружен'}), 400

        return jsonify({
            'path': state['dataset_path'],
            'stats': state['dataset'].get_statistics()
        })

    @app.route('/api/dataset/sample', methods=['GET'])
    def get_sample():
        """Получение случайного изображения из класса"""
        augmentor = get_augmentor()
        if augmentor is None:
            return jsonify({'error': 'Датасет не загружен'}), 400

        class_name = request.args.get('class', '')
        if not class_name:
            class_name = state['dataset'].classes[0]

        try:
            img, path = state['dataset'].get_random_image(class_name)
            return jsonify({
                'image': image_to_base64(img.data),
                'path': str(path),
                'class': class_name
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 400

    @app.route('/api/augmentations/list', methods=['GET'])
    def list_augmentations():
        """Список доступных аугментаций"""
        augmentor = get_augmentor()
        if augmentor is None:
            # Возвращаем список без инициализированного augmentor
            temp = Augmentor.__new__(Augmentor)
            return jsonify(Augmentor.AUGMENTATION_REGISTRY.keys().__iter__().__next__() and
                          [{'key': k} for k in Augmentor.AUGMENTATION_REGISTRY.keys()])

        return jsonify(augmentor.get_available_augmentations())

    @app.route('/api/augmentations/preview', methods=['POST'])
    def preview_augmentation():
        """Предпросмотр применения аугментации"""
        augmentor = get_augmentor()
        if augmentor is None:
            return jsonify({'error': 'Датасет не загружен'}), 400

        data = request.json
        class_name = data.get('class', state['dataset'].classes[0])
        augmentations = data.get('augmentations', [])

        augmentor.clear_augmentations()
        for aug in augmentations:
            augmentor.add_augmentation(
                aug['name'],
                aug.get('params', {}),
                aug.get('probability', 1.0)
            )

        try:
            original, augmented = augmentor.preview(class_name)
            return jsonify({
                'original': image_to_base64(original.data),
                'augmented': image_to_base64(augmented.data)
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 400

    @app.route('/api/augmentations/apply-single', methods=['POST'])
    def apply_single():
        """Применение аугментации к одному изображению (загруженному)"""
        augmentor = get_augmentor()

        if 'image' not in request.files:
            return jsonify({'error': 'Изображение не загружено'}), 400

        file = request.files['image']
        augmentations = json.loads(request.form.get('augmentations', '[]'))

        # Чтение изображения
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img_data = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img = ImageFactory.from_array(img_data)

        # Создаём временный augmentor если нужно
        if augmentor is None:
            augmentor = Augmentor.__new__(Augmentor)
            augmentor.augmentations = []
            augmentor.AUGMENTATION_REGISTRY = Augmentor.AUGMENTATION_REGISTRY

        augmentor.clear_augmentations()
        for aug in augmentations:
            augmentor.add_augmentation(
                aug['name'],
                aug.get('params', {}),
                aug.get('probability', 1.0)
            )

        result = augmentor.apply_single(img)
        return jsonify({
            'original': image_to_base64(img.data),
            'augmented': image_to_base64(result.data)
        })

    @app.route('/api/augmentations/run', methods=['POST'])
    def run_augmentation():
        """Запуск полной аугментации датасета"""
        augmentor = get_augmentor()
        if augmentor is None:
            return jsonify({'error': 'Датасет не загружен'}), 400

        data = request.json
        output_path = data.get('output_path', '')
        train_ratio = data.get('train_ratio', 0.7)
        val_ratio = data.get('val_ratio', 0.15)
        test_ratio = data.get('test_ratio', 0.15)
        augmentation_factor = data.get('augmentation_factor', 2)
        apply_to_splits = data.get('apply_to_splits', ['train'])
        augmentations = data.get('augmentations', [])

        if not output_path:
            return jsonify({'error': 'Не указан путь для сохранения'}), 400

        augmentor.clear_augmentations()
        for aug in augmentations:
            augmentor.add_augmentation(
                aug['name'],
                aug.get('params', {}),
                aug.get('probability', 1.0)
            )

        try:
            stats = augmentor.augment_dataset(
                output_path=output_path,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                augmentation_factor=augmentation_factor,
                apply_to_splits=apply_to_splits
            )
            return jsonify({
                'success': True,
                'stats': stats
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/classes', methods=['GET'])
    def get_classes():
        """Список классов датасета"""
        augmentor = get_augmentor()
        if augmentor is None:
            return jsonify({'error': 'Датасет не загружен'}), 400

        return jsonify({
            'classes': state['dataset'].classes
        })

    @app.route('/api/browse-folder', methods=['GET'])
    def browse_folder():
        """Открыть нативный диалог выбора папки Windows"""
        try:
            import tkinter as tk
            from tkinter import filedialog

            # Создаём скрытое окно tk
            root = tk.Tk()
            root.withdraw()  # Скрываем главное окно
            root.attributes('-topmost', True)  # Поверх всех окон

            # Открываем диалог выбора папки
            folder_path = filedialog.askdirectory(
                title='Выберите папку с датасетом'
            )

            root.destroy()

            if folder_path:
                # Преобразуем в Windows-формат пути
                folder_path = folder_path.replace('/', '\\')
                return jsonify({'path': folder_path})
            else:
                return jsonify({'path': None, 'cancelled': True})

        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return app


def run_server(dataset_path: str = None, host: str = '127.0.0.1', port: int = 5000):
    """Запуск сервера"""
    app = create_app(dataset_path)
    print(f"Сервер запущен: http://{host}:{port}")
    app.run(host=host, port=port, debug=True)


if __name__ == '__main__':
    run_server()
