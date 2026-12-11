import asyncio
import unittest
import tempfile
import hashlib
import json
import importlib.metadata
from pathlib import Path
import joblib

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from project import FEATURES, build_features, create_app, features_as_of, generate, split
from release import decide, routed_to_canary, run_release
from bundle import load_model


class ContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = generate()
        train = split(data, 'train')
        cls.model = Ridge().fit(train[FEATURES], train.delivery_hours)

    def test_late_event_is_excluded(self):
        at = pd.Timestamp('2026-01-01T10:00Z')
        events = pd.DataFrame({'feature': FEATURES + ['load'], 'value': [100, .5, 0, .9],
                               'event_time': [at-pd.Timedelta(hours=2)]*3 + [at-pd.Timedelta(minutes=1)],
                               'arrival_time': [at-pd.Timedelta(hours=1)]*3 + [at+pd.Timedelta(minutes=1)]})
        np.testing.assert_allclose(features_as_of(events, at), [[100, .5, 0]])

    def test_split_boundaries_keep_labels_mature(self):
        frame = build_features(generate())
        for previous, following in [('train', 'validation'), ('validation', 'test'),
                                    ('test', 'update_validation'), ('update_validation', 'replay')]:
            self.assertLessEqual(split(frame, previous).label_ready_at.max(),
                                 split(frame, following).predicted_at.min())
        raw = generate()
        rebuilt = build_features(raw)
        np.testing.assert_allclose(rebuilt[FEATURES], raw[FEATURES])

    def test_request_validation_and_parity(self):
        app = create_app(self.model)
        payload = {'distance_km': 100.0, 'load': .5, 'rain': 0}
        with TestClient(app) as client:
            actual = client.post('/predict', json=payload).json()['hours']
            expected = self.model.predict(pd.DataFrame([[100., .5, 0]], columns=FEATURES))[0]
            self.assertAlmostEqual(actual, expected)
            self.assertAlmostEqual(client.post('/predict', json={'rain': 0, 'load': .5, 'distance_km': 100.0}).json()['hours'], expected)
            self.assertEqual(client.post('/predict', json={'distance_km': 100., 'rain': 0}).status_code, 422)
            self.assertEqual(client.post('/predict', json={**payload, 'rain': 2}).status_code, 422)
            self.assertEqual(client.post('/predict', json={**payload, 'category': 'unknown'}).status_code, 422)

    def test_bundle_rejects_changed_schema_or_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model_path = path / 'delivery-v1.joblib'
            joblib.dump(self.model, model_path)
            manifest = {'version': 'delivery-v1', 'features': FEATURES,
                        'sklearn_version': importlib.metadata.version('scikit-learn'),
                        'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest()}
            (path / 'manifest.json').write_text(json.dumps(manifest))
            self.assertIsNotNone(load_model(path))
            manifest['features'] = list(reversed(FEATURES))
            (path / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                load_model(path)
            manifest['features'] = FEATURES
            (path / 'manifest.json').write_text(json.dumps(manifest))
            model_path.write_bytes(b'broken')
            with self.assertRaises(ValueError):
                load_model(path)

    def test_timeout(self):
        async def slow(_):
            await asyncio.sleep(.2)
        with TestClient(create_app(self.model, slow)) as client:
            self.assertEqual(client.post('/predict', json={'distance_km': 100., 'load': .5, 'rain': 0}).status_code, 503)

    def test_release_guards(self):
        self.assertEqual(decide('v2', 1, 999, 20, 200), ('v2', 0, 'hold_insufficient'))
        self.assertEqual(decide('v2', 0, 1000, 0, 101)[2], 'rollback_latency')
        self.assertEqual(decide('v2', 1, 1000, 11, 50)[2], 'rollback_errors')
        self.assertEqual(routed_to_canary('u17'), routed_to_canary('u17'))

    def test_rollback(self):
        data = build_features(generate())
        events = run_release(self.model, split(data, 'replay'))
        self.assertEqual(events[0]['stage'], 'shadow')
        windows = events[1:]
        self.assertTrue(all(event['n'] >= 1000 for event in windows))
        self.assertGreater(windows[1]['error_reasons']['invalid_feature'], 0)
        self.assertGreater(windows[2]['error_reasons']['feature_unavailable'], 0)
        self.assertEqual(windows[2]['action'], 'rollback_errors')
        self.assertEqual(windows[2]['active_bundle'], 'v1')
        self.assertEqual(windows[3]['active_bundle'], 'v1')
        self.assertEqual(windows[3]['errors'], 0)
        self.assertTrue(windows[2]['drift_candidate'])


if __name__ == '__main__':
    unittest.main()
