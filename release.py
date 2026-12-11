"""Локальная проверка теневого режима, канарейки и отката."""
import hashlib
import time

import numpy as np
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp

from project import create_app


def routed_to_canary(user_id, share=.05):
    digest = hashlib.sha256(str(user_id).encode()).digest()
    return int.from_bytes(digest[:8], 'big') < share * 2**64


def decide(active, consecutive_bad, count, errors, p95_ms, *, minimum=1000):
    if active == 'v1':
        return 'v1', 0, 'stable'
    if count < minimum:
        return active, 0, 'hold_insufficient'
    if p95_ms > 100:
        return 'v1', 0, 'rollback_latency'
    consecutive_bad = consecutive_bad + 1 if errors / count > .01 else 0
    if consecutive_bad >= 2:
        return 'v1', 0, 'rollback_errors'
    return active, consecutive_bad, 'hold' if consecutive_bad else 'observe'


def run_release(model, frame, candidate_model=None, reference_load=None):
    """Фиксированный поток: тень, канарейка, два отказа и восстановление.

    В каждом окне 22 000 новых ID; входы повторно выбираются из replay.
    Реальные запросы выполняются для назначенных кандидату заказов и их тени.
    """
    candidate_model = candidate_model if candidate_model is not None else model
    rng = np.random.default_rng(2026)
    baseline = frame['load'].to_numpy() if reference_load is None else np.asarray(reference_load)
    counter = {'window': -1, 'position': 0}
    events, streak, active = [], 0, 'v2'

    async def candidate_features(request):
        if counter['position'] % 10 == 0:
            if counter['window'] == 1:
                return 2.0  # Источник нарушил диапазон признака.
            if counter['window'] == 2:
                raise ConnectionError('feature source unavailable')
        return request.load

    with TestClient(create_app(model, version='v1')) as stable, \
         TestClient(create_app(candidate_model, candidate_features, version='v2')) as candidate:
        shadow_diffs = []
        for row in frame.iloc[:100].itertuples():
            payload = {'distance_km': float(row.distance_km), 'load': float(row.load), 'rain': int(row.rain)}
            serving = stable.post('/predict', json=payload)
            shadow = candidate.post('/predict', json=payload)
            serving.raise_for_status()
            shadow.raise_for_status()
            shadow_diffs.append(abs(serving.json()['hours'] - shadow.json()['hours']))
        events.append({'stage': 'shadow', 'served_version': 'v1', 'shadow_version': 'v2',
                       'n': len(shadow_diffs), 'max_difference': max(shadow_diffs)})
        for window in range(4):
            ids = np.arange(window * 22000, (window + 1) * 22000)
            chosen = [int(key) for key in ids if routed_to_canary(key)]
            indices = rng.integers(0, len(frame), size=len(chosen))
            rows = frame.iloc[indices]
            errors = 0
            reasons = {}
            latencies, shadow_diffs, observed = [], [], []
            for pos, row in enumerate(rows.itertuples()):
                counter.update(window=window, position=pos)
                load = min(1., row.load + .35) if window >= 2 else row.load
                payload = {'distance_km': float(row.distance_km), 'load': float(load), 'rain': int(row.rain)}
                shadow = stable.post('/predict', json=payload)
                start = time.perf_counter()
                response = candidate.post('/predict', json=payload) if active == 'v2' else stable.post('/predict', json=payload)
                latencies.append((time.perf_counter() - start) * 1000)
                if response.status_code != 200:
                    errors += 1
                    reason = response.json().get('detail', 'unknown')
                    reasons[reason] = reasons.get(reason, 0) + 1
                observed.append(load)
                if response.status_code == 200 and shadow.status_code == 200:
                    shadow_diffs.append(abs(response.json()['hours'] - shadow.json()['hours']))
            n = len(rows)
            p95 = float(np.quantile(latencies, .95))
            statistic = float(ks_2samp(baseline, observed).statistic)
            before = active
            active, streak, action = decide(active, streak, n, errors, p95)
            events.append({'stage': 'canary', 'window': window, 'assigned': before, 'active_bundle': active,
                           'traffic': len(ids), 'routed_stable': len(ids) if before == 'v1' else len(ids) - n, 'n': n, 'errors': errors, 'error_rate': errors / n, 'p95_ms': p95,
                           'shadow_max_difference': max(shadow_diffs, default=None), 'load_ks': statistic,
                           'error_reasons': reasons,
                           'drift_candidate': statistic >= .2, 'action': action})
    return events
