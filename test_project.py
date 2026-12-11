import asyncio
import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from project import FEATURES, build_features, create_app, features_as_of, generate, split
from release import run_release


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

    def test_timeout(self):
        async def slow(_):
            await asyncio.sleep(.2)
        with TestClient(create_app(self.model, slow)) as client:
            self.assertEqual(client.post('/predict', json={'distance_km': 100., 'load': .5, 'rain': 0}).status_code, 503)

    def test_rollback(self):
        data = build_features(generate())
        events = run_release(self.model, split(data, 'replay'))
        self.assertTrue(all(event['n'] >= 30 for event in events))
        self.assertGreater(events[1]['errors'], 0)
        self.assertEqual(events[2]['action'], 'rollback')
        self.assertEqual(events[2]['active_bundle'], 'v1')
        self.assertEqual(events[3]['active_bundle'], 'v1')
        self.assertTrue(events[2]['drift_candidate'])


if __name__ == '__main__':
    unittest.main()
