"""Локальное воспроизведение запросов, мониторинга и отката."""
import asyncio
import hashlib
import time

import numpy as np
from fastapi.testclient import TestClient
from scipy.stats import ks_2samp

from project import FEATURES, create_app


def run_release(model, frame, candidate_model=None):
    """Четыре окна по 1000 запросов кандидата, каждый с теневым v1.

    Трафик назначается пользователю хешем, но воспроизводятся только попавшие
    в canary заказы. Для двух окон подмешиваются ошибки источника.
    """
    selected = frame[frame.order_id.map(
        lambda key: int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], 'big') < .05 * 2**64)]
    # Используем независимые запросы из разных дней; в небольшом потоке окна меньше.
    selected = selected.reset_index(drop=True)
    if len(selected) < 120:
        raise ValueError('not enough replay rows')
    baseline = frame['load'].to_numpy()
    candidate_model = candidate_model if candidate_model is not None else model
    size = len(selected) // 4
    events, streak, active = [], 0, 'v2'
    counter = {'window': 0, 'position': 0}

    async def candidate_features(request):
        # Одна из воспроизводимых ошибок: источник возвращает недопустимый ответ.
        if counter['window'] in (1, 2) and counter['position'] % 10 == 0:
            raise ConnectionError('feature source unavailable')
        return request.load

    with TestClient(create_app(model, version='v1')) as stable, \
         TestClient(create_app(candidate_model, candidate_features, version='v2')) as candidate:
        for window in range(4):
            rows = selected.iloc[window*size:(window+1)*size]
            errors = 0
            latencies, shadow_diffs, observed = [], [], []
            for pos, row in enumerate(rows.itertuples()):
                counter.update(window=window, position=pos)
                load = min(1., row.load + .35) if window >= 2 else row.load
                payload = {'distance_km': float(row.distance_km), 'load': float(load), 'rain': int(row.rain)}
                shadow = stable.post('/predict', json=payload)
                start = time.perf_counter()
                response = candidate.post('/predict', json=payload) if active == 'v2' else stable.post('/predict', json=payload)
                latencies.append((time.perf_counter() - start) * 1000)
                errors += response.status_code != 200
                observed.append(load)
                if response.status_code == 200 and shadow.status_code == 200:
                    shadow_diffs.append(abs(response.json()['hours'] - shadow.json()['hours']))
            n = len(rows)
            rate = errors / n
            statistic = float(ks_2samp(baseline, observed).statistic)
            sufficient = n >= 30
            streak = streak + 1 if sufficient and rate > .01 else 0
            before = active
            if streak >= 2 or (sufficient and latencies and float(np.quantile(latencies, .95)) > 100):
                active = 'v1'
            events.append({'window': window, 'assigned': before, 'active_bundle': active,
                           'n': n, 'errors': errors, 'error_rate': rate, 'p95_ms': float(np.quantile(latencies, .95)) if latencies else None,
                           'shadow_max_difference': max(shadow_diffs, default=None), 'load_ks': statistic,
                           'data_quality': 'feature_unavailable' if errors else 'ok',
                           'drift_candidate': statistic >= .2,
                           'action': 'rollback' if before != active else ('hold_insufficient' if not sufficient else 'observe')})
    return events
