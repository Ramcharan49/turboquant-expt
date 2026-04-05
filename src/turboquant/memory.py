from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import psutil


@dataclass(frozen=True)
class MemoryMeasurement:
    result: Any
    wall_time_s: float
    peak_rss_mb: float


def measure_call(func: Callable[..., Any], *args: Any, sample_interval: float = 0.01, **kwargs: Any) -> MemoryMeasurement:
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    running = True

    def sampler() -> None:
        nonlocal peak_rss
        while running:
            try:
                peak_rss = max(peak_rss, process.memory_info().rss)
            except psutil.Error:
                break
            time.sleep(sample_interval)

    thread = threading.Thread(target=sampler, daemon=True)
    start = time.perf_counter()
    thread.start()
    try:
        result = func(*args, **kwargs)
    finally:
        running = False
        thread.join(timeout=1.0)
    wall_time = time.perf_counter() - start
    peak_rss_mb = peak_rss / (1024 * 1024)
    return MemoryMeasurement(result=result, wall_time_s=wall_time, peak_rss_mb=peak_rss_mb)
