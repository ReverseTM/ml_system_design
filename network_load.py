"""Короткая проверка локального HTTP-сервера при 20 запросах/с."""
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from service import app

sock = socket.socket()
sock.bind(('127.0.0.1', 0))
sock.listen(128)
port = sock.getsockname()[1]
server = uvicorn.Server(uvicorn.Config(app, log_level='error', lifespan='on'))
thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
thread.start()
try:
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError('server failed to start')
        time.sleep(.01)
    url = f'http://127.0.0.1:{port}/predict'
    payload = {'distance_km': 100.0, 'load': .5, 'rain': 0}
    with httpx.Client(timeout=5, limits=httpx.Limits(max_connections=8)) as client:
        for _ in range(20):
            client.post(url, json=payload).raise_for_status()
        def request(target):
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sent = time.perf_counter()
            try:
                response = client.post(url, json=payload)
                status = response.status_code
            except httpx.RequestError:
                status = None
            return {'schedule_lag_ms': (sent-target)*1000, 'latency_ms': (time.perf_counter()-sent)*1000,
                    'status': status}
        start = time.perf_counter() + .5
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(request, [start + i/20 for i in range(100)]))
        elapsed = time.perf_counter() - start
    report = {'target_rps': 20, 'requests': len(rows), 'elapsed_s': elapsed, 'achieved_rps': len(rows)/elapsed,
              'errors': sum(r['status'] != 200 for r in rows),
              'p95_ms': float(np.quantile([r['latency_ms'] for r in rows], .95)),
              'max_schedule_lag_ms': max(r['schedule_lag_ms'] for r in rows), 'rows': rows}
    Path('reports/network_load.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'rows'}, indent=2))
finally:
    server.should_exit = True
    thread.join(timeout=10)
    sock.close()
