from turboquant.memory import measure_call


def test_measure_call_reports_wall_time_and_peak_memory() -> None:
    def allocate() -> int:
        payload = [b"x" * 1024 for _ in range(100)]
        return len(payload)

    result = measure_call(allocate)

    assert result.result == 100
    assert result.wall_time_s >= 0.0
    assert result.peak_rss_mb > 0.0
