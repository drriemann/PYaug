"""
Точка входа для запуска приложения PYaug
"""

import argparse
import os
import sys
from pathlib import Path

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).parent))

from pyaug.backend.app import run_server


def main():
    parser = argparse.ArgumentParser(
        description='PYaug - Аугментация изображений для задачи классификации'
    )
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default=None,
        help='Путь к датасету (опционально)'
    )
    parser.add_argument(
        '--host',
        type=str,
        default='127.0.0.1',
        help='Хост сервера (по умолчанию: 127.0.0.1)'
    )
    parser.add_argument(
        '--port', '-p',
        type=int,
        default=5000,
        help='Порт сервера (по умолчанию: 5000)'
    )

    args = parser.parse_args()

    # Печатаем баннер только один раз (не в reloader процессе Flask)
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        print("=" * 50)
        print("  PYaug - Аугментация изображений")
        print("=" * 50)
        print(f"\nЗапуск сервера на http://{args.host}:{args.port}")
        print("Нажмите Ctrl+C для остановки\n")

    run_server(
        dataset_path=args.dataset,
        host=args.host,
        port=args.port
    )


if __name__ == '__main__':
    main()
