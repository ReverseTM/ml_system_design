"""Загрузка локального артефакта с проверкой манифеста."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
from project import FEATURES


def load_model(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'delivery-v1.joblib'
    if (manifest['features'] != FEATURES or manifest['version'] != 'delivery-v1'
            or manifest['sklearn_version'] != importlib.metadata.version('scikit-learn')
            or manifest['model_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('model bundle is incompatible or damaged')
    # Загружаются только артефакты, созданные этим проектом в доверенной среде.
    return joblib.load(path)
