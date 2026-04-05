from pathlib import Path

import yaml

from turboquant.config import load_config


def test_load_config_builds_typed_config_and_output_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    output_dir = tmp_path / "results"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
                    "gguf_path": "models/qwen.gguf",
                    "dtype": "float16",
                    "low_cpu_mem_usage": True,
                },
                "runtime": {
                    "preferred": "transformers",
                    "allow_llamacpp_fallback": True,
                },
                "contexts": [2048, 4096],
                "needle": {
                    "positions": ["early", "late"],
                    "answer_style": "exact",
                },
                "prompting": {
                    "use_chat_template": True,
                    "token_tolerance": 16,
                },
                "execution": {
                    "show_progress": False,
                    "write_partial_results": True,
                    "fail_fast": False,
                },
                "offline": {
                    "methods": ["tq_prod"],
                    "bits": [2.5],
                    "sample_layers": "all",
                },
                "live": {
                    "transformers": {
                        "cache_variants": ["dynamic_fp16", "quantized_int4"],
                        "max_new_tokens": 24,
                        "repetitions": 2,
                    },
                    "llamacpp": {
                        "cache_type_k": ["f16", "q4_0"],
                        "cache_type_v": ["f16", "q4_0"],
                    },
                },
                "output": {"dir": str(output_dir)},
                "seed": 7,
            }
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.model.hf_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.model.dtype == "float16"
    assert config.model.low_cpu_mem_usage is True
    assert config.runtime.preferred == "transformers"
    assert config.contexts == [2048, 4096]
    assert config.prompting.use_chat_template is True
    assert config.prompting.token_tolerance == 16
    assert config.execution.show_progress is False
    assert config.execution.write_partial_results is True
    assert config.output.dir == output_dir
    assert config.output.plots_dir == output_dir / "plots"
    assert config.live.transformers.max_new_tokens == 24
    assert config.live.transformers.repetitions == 2
    assert config.seed == 7
