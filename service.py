"""Запуск: uvicorn service:app --host 127.0.0.1 --port 8000."""
from pathlib import Path
import joblib
from project import create_app

path = Path(__file__).resolve().parent / 'reports' / 'delivery-v1.joblib'
app = create_app(joblib.load(path))
