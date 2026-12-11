"""Запуск после обучения: uvicorn service:app --host 127.0.0.1 --port 8000."""
from pathlib import Path
from bundle import load_model
from project import create_app

app = create_app(load_model(Path(__file__).resolve().parent / 'reports'))
