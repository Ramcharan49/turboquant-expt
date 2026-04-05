from turboquant.prompts import build_needle_prompt, build_prompt_pack


class _TokenizerStub:
    eos_token = "<eos>"

    def __call__(self, text: str, **_: object) -> dict:
        return {"input_ids": text.split()}

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        text = messages[0]["content"]
        if add_generation_prompt:
            return f"<user> {text} <assistant>"
        return f"<user> {text}"


def test_build_needle_prompt_contains_single_needle_and_question() -> None:
    case = build_needle_prompt(
        context_length=256,
        position="middle",
        needle_text="The launch code is ALPHA-42.",
        question="What is the launch code?",
        seed=11,
    )

    assert case.prompt.count("The launch code is ALPHA-42.") == 1
    assert "What is the launch code?" in case.prompt
    assert case.expected_answer == "The launch code is ALPHA-42."
    assert case.position == "middle"
    assert case.context_length == 256


def test_build_prompt_pack_hits_target_token_budget_with_chat_template() -> None:
    cases = build_prompt_pack(
        contexts=[64],
        positions=["middle"],
        answer_style="exact",
        seed=5,
        tokenizer=_TokenizerStub(),
        use_chat_template=True,
        token_tolerance=4,
    )

    assert len(cases) == 1
    case = cases[0]
    assert case.target_context_length == 64
    assert abs(case.actual_prompt_tokens - 64) <= 4
    assert case.prompt.startswith("<user>")
    assert case.prompt.count(case.expected_answer) == 1


def test_build_prompt_pack_plain_rendering_stays_plain_text() -> None:
    cases = build_prompt_pack(
        contexts=[48],
        positions=["late"],
        answer_style="exact",
        seed=3,
        tokenizer=_TokenizerStub(),
        use_chat_template=False,
        token_tolerance=4,
    )

    assert len(cases) == 1
    case = cases[0]
    assert not case.prompt.startswith("<user>")
    assert abs(case.actual_prompt_tokens - 48) <= 4
