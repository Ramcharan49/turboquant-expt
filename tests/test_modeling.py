from turboquant.modeling import build_model_load_kwargs


class _TorchStub:
    float16 = "FLOAT16"
    float32 = "FLOAT32"


def test_build_model_load_kwargs_uses_dtype_field_and_low_cpu_mem_usage() -> None:
    kwargs = build_model_load_kwargs(_TorchStub, dtype_name="float16", low_cpu_mem_usage=True)

    assert kwargs["dtype"] == "FLOAT16"
    assert kwargs["low_cpu_mem_usage"] is True


def test_build_model_load_kwargs_supports_auto_dtype() -> None:
    kwargs = build_model_load_kwargs(_TorchStub, dtype_name="auto", low_cpu_mem_usage=False)

    assert kwargs["dtype"] == "auto"
    assert kwargs["low_cpu_mem_usage"] is False
