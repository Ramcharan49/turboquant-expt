import numpy as np

from turboquant.kv_extract import KVCacheSample
from turboquant.offline_eval import evaluate_kv_sample, select_kv_samples


def test_evaluate_kv_sample_emits_expected_result_row() -> None:
    tensor = np.arange(24, dtype=np.float64).reshape(1, 2, 3, 4)
    sample = KVCacheSample(
        layer_index=2,
        kv_kind="k",
        tensor=tensor,
        dtype="float16",
        shape=tensor.shape,
        seq_len=3,
        head_dim=4,
        num_heads=2,
    )

    row = evaluate_kv_sample(sample, bit_budget=2.5, method="tq_prod", seed=9)

    assert row["layer_index"] == 2
    assert row["kv_kind"] == "k"
    assert row["bit_budget"] == 2.5
    assert row["compression_ratio"] > 1.0
    assert row["attention_dot_mae"] >= 0.0


def test_select_kv_samples_supports_last_and_stride_specs() -> None:
    samples = [
        KVCacheSample(
            layer_index=layer_index,
            kv_kind="k",
            tensor=np.zeros((1, 1, 1, 2)),
            dtype="float16",
            shape=(1, 1, 1, 2),
            seq_len=1,
            head_dim=2,
            num_heads=1,
        )
        for layer_index in range(6)
    ]

    last_two = select_kv_samples(samples, "last:2")
    stride_two = select_kv_samples(samples, "stride:2")

    assert [sample.layer_index for sample in last_two] == [4, 5]
    assert [sample.layer_index for sample in stride_two] == [0, 2, 4]
