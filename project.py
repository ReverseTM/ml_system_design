"""Учебный прогноз срока доставки: данные, оценка, API и воспроизведение выпуска."""
import asyncio
import hashlib
import json
import os
import platform
import importlib.metadata
import time
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent
FEATURES = ['distance_km', 'load', 'rain']
SEED = 2026
CONFIG = {'seed': SEED, 'per_day': 200, 'days': 134, 'rain_probability': .25,
          'distance_km': [0, 1000], 'load': [0, 1], 'noise_std_hours': 3,
          'train_days': [0, 60], 'validation_days': [67, 80], 'test_days': [87, 100],
          'update_validation_days': [107, 114], 'replay_days': [121, 134], 'maturity_days': 7, 'arrival_delay_hours': 1,
          'update_max_mae': 5.0, 'update_max_regression': .2, 'max_api_p95_ms': 100.0}


def generate(config=CONFIG):
    rng = np.random.default_rng(config['seed'])
    n = config['per_day'] * config['days']
    day = np.repeat(np.arange(config['days']), config['per_day'])
    predicted = pd.Timestamp('2026-01-01', tz='UTC') + pd.to_timedelta(day, unit='D')
    distance = rng.uniform(*config['distance_km'], n)
    load = rng.uniform(*config['load'], n)
    rain = rng.binomial(1, config['rain_probability'], n)
    outcome = np.clip(12 + .04*distance + 18*load + 6*rain + rng.normal(0, config['noise_std_hours'], n), 1, 168)
    return pd.DataFrame({'order_id': np.arange(n), 'day': day, 'predicted_at': predicted,
        'event_time': predicted - pd.Timedelta(hours=2), 'arrival_time': predicted - pd.Timedelta(hours=1),
        'label_available_at': predicted + pd.to_timedelta(outcome + config['arrival_delay_hours'], unit='h'),
        'label_ready_at': predicted + pd.Timedelta(days=config['maturity_days'], hours=config['arrival_delay_hours']),
        'distance_km': distance, 'load': load, 'rain': rain, 'delivery_hours': outcome})


def known_events(events, decision_times):
    return events[(events.event_time <= decision_times) & (events.arrival_time <= decision_times)]


def features_as_of(events, at):
    """Последние известные значения по каждому полю на момент решения."""
    known = known_events(events, at)
    latest = known.sort_values('event_time').drop_duplicates('feature', keep='last')
    values = dict(zip(latest.feature, latest.value))
    if set(values) != set(FEATURES):
        raise ValueError('required feature missing')
    return np.array([[values[key] for key in FEATURES]], dtype=float)


def build_features(frame):
    """Восстановить значения из событий, доступных к моменту заказа."""
    parts = []
    for name in FEATURES:
        part = frame[['order_id', 'predicted_at', 'event_time', 'arrival_time', name]].copy()
        part = part.rename(columns={name: 'value'})
        part['feature'] = name
        parts.append(part)
    events = pd.concat(parts, ignore_index=True)
    # Часть событий произошла вовремя, но поступила после принятия решения.
    late = events[(events.feature == 'load') & (events.order_id % 10 == 0)].copy()
    late['value'] = 1.0 - late['value']
    late['event_time'] = late['predicted_at'] - pd.Timedelta(minutes=1)
    late['arrival_time'] = late['predicted_at'] + pd.Timedelta(minutes=1)
    events = pd.concat([events, late], ignore_index=True)
    known = known_events(events, events.predicted_at)
    latest = known.sort_values('event_time').drop_duplicates(['order_id', 'feature'], keep='last')
    values = latest.pivot(index='order_id', columns='feature', values='value').reset_index()
    if values[FEATURES].isna().any().any() or len(values) != len(frame):
        raise ValueError('missing historical features')
    return frame.drop(columns=FEATURES).merge(values, on='order_id', validate='one_to_one')


def split(frame, name):
    start, end = CONFIG[name + '_days']
    return frame[(frame.day >= start) & (frame.day < end)].copy()


def bootstrap_difference(y, first, second, blocks, rng, repeats=1000):
    unique = np.unique(blocks)
    differences = []
    indices = {block: np.flatnonzero(blocks == block) for block in unique}
    for _ in range(repeats):
        chosen = rng.choice(unique, len(unique), replace=True)
        selected = np.concatenate([indices[block] for block in chosen])
        differences.append(mean_absolute_error(y[selected], first[selected]) - mean_absolute_error(y[selected], second[selected]))
    return np.quantile(differences, [.025, .975]).tolist()


def train_and_evaluate(frame):
    train, valid, test = (split(frame, name) for name in ('train', 'validation', 'test'))
    x_train, y_train = train[FEATURES], train.delivery_hours
    baseline = float(y_train.median())
    linear = Ridge(alpha=1).fit(x_train, y_train)
    complex_model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, random_state=SEED).fit(x_train, y_train)
    candidates = {'constant': lambda x: np.full(len(x), baseline), 'linear': linear.predict, 'boosting': complex_model.predict}
    selection = valid[valid.day < 74]
    calibration = valid[valid.day >= 74]
    validation = {name: float(mean_absolute_error(selection.delivery_hours, fn(selection[FEATURES]))) for name, fn in candidates.items()}
    winner = min(('linear', 'boosting'), key=validation.get)
    model = linear if winner == 'linear' else complex_model
    # Интервал строится на валидации; тест не участвует в выборе ширины.
    radius = float(np.quantile(np.abs(calibration.delivery_hours - model.predict(calibration[FEATURES])), .9))
    y = test.delivery_hours.to_numpy()
    predictions = {name: np.asarray(fn(test[FEATURES])) for name, fn in candidates.items()}
    selected = predictions[winner]
    far = test.distance_km.to_numpy() >= 800
    result = {'counts': {'train': len(train), 'validation': len(valid), 'selection': len(selection), 'calibration': len(calibration), 'test': len(test), 'far_test': int(far.sum()),
                         'gap_rows_excluded': int(len(frame) - sum(len(split(frame, n)) for n in ('train','validation','test','update_validation','replay')))},
              'validation_mae': validation, 'winner': winner,
              'test_mae': {name: float(mean_absolute_error(y, pred)) for name, pred in predictions.items()},
              'test_underestimation_hours': float(np.maximum(y-selected, 0).mean()),
              'far_mae': float(mean_absolute_error(y[far], selected[far])),
              'interval': {'radius': radius, 'coverage': float(np.mean(np.abs(y-selected) <= radius)), 'width': 2*radius},
              'constant_minus_chosen_mae_ci95': bootstrap_difference(y, predictions['constant'], selected, test.day.to_numpy(), np.random.default_rng(SEED))}
    return model, result


class Request(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    distance_km: float = Field(ge=0, le=1000)
    load: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)


def create_app(model, feature_provider=None, version='delivery-v1'):
    app = FastAPI()
    async def default_provider(request):
        return request.load
    provider = feature_provider or default_provider

    @app.post('/predict')
    async def predict(request: Request):
        try:
            load = await asyncio.wait_for(provider(request), timeout=.02)
        except (asyncio.TimeoutError, ConnectionError):
            raise HTTPException(status_code=503, detail='feature_unavailable')
        if not isinstance(load, (float, int)) or not np.isfinite(load) or not 0 <= load <= 1:
            raise HTTPException(status_code=503, detail='invalid_feature')
        x = pd.DataFrame([[request.distance_km, load, request.rain]], columns=FEATURES)
        return {'hours': float(model.predict(x)[0]), 'version': version}
    return app


def benchmark(model, valid):
    x = valid[FEATURES].iloc[:128]
    # Сравнение одинаковых 128 строк: по одной и одним пакетом.
    model.predict(x)
    measurements = {'single_calls': [], 'batch': []}
    for _ in range(30):
        start = time.perf_counter()
        for i in range(len(x)):
            model.predict(x.iloc[i:i+1])
        measurements['single_calls'].append((time.perf_counter()-start)*1000)
        start = time.perf_counter()
        model.predict(x)
        measurements['batch'].append((time.perf_counter()-start)*1000)
    app = create_app(model)
    payload = {'distance_km': 100.0, 'load': .5, 'rain': 0}
    with TestClient(app) as client:
        for _ in range(20): client.post('/predict', json=payload).raise_for_status()
        times = []
        for _ in range(300):
            start = time.perf_counter()
            client.post('/predict', json=payload).raise_for_status()
            times.append((time.perf_counter()-start)*1000)
    return {'raw_ms': measurements, 'model_batch_median_ms': {k: float(np.median(v)) for k,v in measurements.items()},
            'model_batch_p95_ms': {k: float(np.quantile(v,.95)) for k,v in measurements.items()},
            'api_raw_ms': times, 'api_p50_ms': float(np.median(times)), 'api_p95_ms': float(np.quantile(times,.95)),
            'scope': 'sequential TestClient, includes HTTP serialization; no network or load generator'}


def run():
    reports = ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    data = build_features(generate())
    data.to_csv(reports / 'data.csv', index=False)
    digest = hashlib.sha256((reports / 'data.csv').read_bytes()).hexdigest()
    model, evaluation = train_and_evaluate(data)
    timing = benchmark(model, split(data, 'validation'))
    # Повторный кандидат обучается на периодах, метки которых созрели до replay.
    replay_data = split(data, 'replay')
    # The update is checked on a later mature period before the new replay starts.
    update_validation = split(data, 'update_validation')
    prior = data[data.label_ready_at <= update_validation.predicted_at.min()]
    candidate = Ridge(alpha=1).fit(prior[FEATURES], prior.delivery_hours)
    candidate_validation_mae = float(mean_absolute_error(update_validation.delivery_hours, candidate.predict(update_validation[FEATURES])))
    current_validation_mae = float(mean_absolute_error(update_validation.delivery_hours, model.predict(update_validation[FEATURES])))
    if update_validation.label_ready_at.max() > replay_data.predicted_at.min():
        raise ValueError('update validation labels are not mature')
    candidate_timing = benchmark(candidate, update_validation)
    accepted = (candidate_validation_mae <= CONFIG['update_max_mae']
                and candidate_validation_mae <= current_validation_mae + CONFIG['update_max_regression']
                and candidate_timing['api_p95_ms'] <= CONFIG['max_api_p95_ms'])
    from release import run_release
    log = run_release(model, replay_data, candidate, split(data, 'train').load) if accepted else []
    update_mae = float(mean_absolute_error(replay_data.delivery_hours, candidate.predict(replay_data[FEATURES])))
    current_mae = float(mean_absolute_error(replay_data.delivery_hours, model.predict(replay_data[FEATURES])))
    update = {'candidate_validation_mae': candidate_validation_mae, 'current_validation_mae': current_validation_mae,
              'candidate_replay_mae': update_mae, 'current_replay_mae': current_mae,
              'gate_max_mae': CONFIG['update_max_mae'], 'max_regression': CONFIG['update_max_regression'],
              'candidate_api_p95_ms': candidate_timing['api_p95_ms'], 'gate_api_p95_ms': CONFIG['max_api_p95_ms'],
              'decision': 'eligible' if accepted else 'keep_current',
              'limitation': 'retrospective local check after labels mature; no production promotion'}
    model_path = reports / 'delivery-v1.joblib'
    joblib.dump(model, model_path)
    manifest = {'version': 'delivery-v1', 'features': FEATURES, 'data_sha256': digest,
                'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                'sklearn_version': importlib.metadata.version('scikit-learn')}
    (reports / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # Модельные сигналы не подменяют качество по созревшим меткам.
    reference_load = split(data, 'train').load.mean()
    replay_load = replay_data.load.mean()
    monitoring = {'reference_mean_load': float(reference_load), 'replay_mean_load': float(replay_load),
                  'ready_replay_rows_at_last_prediction': int((replay_data.label_ready_at <= replay_data.predicted_at.max()).sum()),
                  'replay_rows': len(replay_data), 'interpretation': 'quality requires fully delivered cohort labels'}
    ready = replay_data[replay_data.label_ready_at <= replay_data.predicted_at.max()]
    monitoring['mature_mae'] = float(mean_absolute_error(ready.delivery_hours, model.predict(ready[FEATURES]))) if len(ready) else None
    as_of = replay_data.predicted_at.max()
    monitoring['cohorts'] = []
    for day, cohort in replay_data.groupby('day'):
        is_ready = bool((cohort.label_ready_at <= as_of).all())
        monitoring['cohorts'].append({'day': int(day), 'n': len(cohort), 'ready': is_ready,
            'mae': float(mean_absolute_error(cohort.delivery_hours, model.predict(cohort[FEATURES]))) if is_ready else None})
    result = {'config': CONFIG, 'data_sha256': digest, 'python': platform.python_version(),
              'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'fastapi')},
              'evaluation': evaluation,
              'monitoring': monitoring,
              'timing': timing, 'replay': log, 'retraining': update}
    (reports / 'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({'evaluation': evaluation, 'api_p95_ms': timing['api_p95_ms'], 'retraining': update}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
