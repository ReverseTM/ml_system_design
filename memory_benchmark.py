"""Замер максимального RSS для одиночных и пакетных прогнозов в отдельных процессах."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import time


def worker(mode, queue):
    import joblib
    import numpy as np
    import pandas as pd
    from project import FEATURES

    model = joblib.load('reports/delivery-v1.joblib')
    frame = pd.DataFrame(np.tile([100., .5, 0.], (128, 1)), columns=FEATURES)
    batch_predictions = model.predict(frame)
    single_predictions = np.concatenate([model.predict(frame.iloc[i:i+1]) for i in range(len(frame))])
    np.testing.assert_allclose(batch_predictions, single_predictions, rtol=1e-12, atol=1e-12)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        if mode == 'batch':
            model.predict(frame)
        else:
            for i in range(len(frame)):
                model.predict(frame.iloc[i:i+1])
        times.append((time.perf_counter() - start) * 1000)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    rss_bytes = rss if sys.platform == 'darwin' else rss * 1024
    queue.put({'mode': mode, 'rss_peak_bytes': rss_bytes,
               'model_bytes': os.path.getsize('reports/delivery-v1.joblib'),
               'median_ms': float(np.median(times)), 'p95_ms': float(np.quantile(times, .95)), 'times_ms': times})


def main():
    ctx = mp.get_context('spawn')
    result = []
    for mode in ('single', 'batch'):
        queue = ctx.Queue()
        process = ctx.Process(target=worker, args=(mode, queue))
        process.start()
        process.join(60)
        if process.is_alive():
            process.terminate()
            process.join()
            raise TimeoutError(mode)
        if process.exitcode != 0:
            raise RuntimeError(f'{mode} failed: {process.exitcode}')
        result.append(queue.get(timeout=5))
    Path('reports/memory.json').write_text(json.dumps(result, indent=2))
    print(json.dumps([{k: v for k, v in row.items() if k != 'times_ms'} for row in result], indent=2))


if __name__ == '__main__':
    main()
