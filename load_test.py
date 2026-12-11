"""Проверка заданного потока через локальный TestClient; не сетевой тест."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib
import numpy as np
from fastapi.testclient import TestClient
from project import create_app

model = joblib.load('reports/delivery-v1.joblib')
payload = {'distance_km': 100.0, 'load': .5, 'rain': 0}
with TestClient(create_app(model)) as client:
    def send(target):
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        actual = time.perf_counter()
        response = client.post('/predict', json=payload)
        return {'schedule_lag_ms': (actual-target)*1000, 'latency_ms': (time.perf_counter()-actual)*1000, 'status': response.status_code}
    start = time.perf_counter() + .5
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(send, [start + i/20 for i in range(100)]))
    elapsed = time.perf_counter() - start
report = {'target_rps': 20, 'requests': len(results), 'elapsed_s': elapsed,
          'achieved_rps': len(results)/elapsed, 'errors': sum(r['status'] != 200 for r in results),
          'p95_ms': float(np.quantile([r['latency_ms'] for r in results], .95)),
          'max_schedule_lag_ms': max(r['schedule_lag_ms'] for r in results), 'results': results}
Path('reports/load.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k:v for k,v in report.items() if k != 'results'}, indent=2))
