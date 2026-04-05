from turboquant.live_eval_llamacpp import build_llamacpp_command


def test_build_llamacpp_command_includes_cache_flags() -> None:
    command = build_llamacpp_command(
        llama_cli="llama-cli.exe",
        gguf_path="models/qwen.gguf",
        prompt="hello",
        max_new_tokens=32,
        cache_type_k="q4_0",
        cache_type_v="q8_0",
    )

    assert command[:2] == ["llama-cli.exe", "-m"]
    assert "-ctk" in command
    assert "q4_0" in command
    assert "-ctv" in command
    assert "q8_0" in command

