from turboquant.live_eval_transformers import (
    decode_generation_outputs,
    extract_predicted_answer,
    score_generated_answer,
)


class _DecodeTokenizerStub:
    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        text = " ".join(str(token) for token in ids)
        return {
            "1 2 3 4": "prompt text The hidden answer is Needle-42. generated tail",
            "3 4": "generated tail",
        }.get(text, text)


def test_decode_generation_outputs_uses_generated_tail_only() -> None:
    decoded = decode_generation_outputs(
        _DecodeTokenizerStub(),
        input_ids=[1, 2],
        output_ids=[1, 2, 3, 4],
    )

    assert decoded["prompt_tokens"] == 2
    assert decoded["generated_tokens"] == 2
    assert decoded["full_decoded_text"].startswith("prompt text")
    assert decoded["generated_text"] == "generated tail"


def test_score_generated_answer_ignores_answer_that_only_exists_in_prompt() -> None:
    scored = score_generated_answer(
        generated_text="Filler 19: This transcript entry is irrelevant context.",
        expected_answer="The hidden answer is Needle-42.",
    )

    assert scored["retrieval_success_exact"] is False
    assert scored["retrieval_success_contains"] is False


def test_extract_predicted_answer_prefers_first_non_empty_sentence() -> None:
    predicted = extract_predicted_answer(
        "\n\nThe hidden answer is Needle-42.\nBut here is extra chatter."
    )

    assert predicted == "The hidden answer is Needle-42."
