from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, List


@dataclass(frozen=True)
class PromptCase:
    prompt: str
    expected_answer: str
    context_length: int
    target_context_length: int
    actual_prompt_tokens: int
    position: str
    needle_text: str
    question: str


def _filler_segments(target_segments: int, seed: int) -> List[str]:
    rng = random.Random(seed)
    segments = []
    for idx in range(target_segments):
        token = rng.choice(["archive", "signal", "memo", "record", "transcript"])
        segments.append(f"Filler {idx}: This {token} entry is irrelevant context.")
    return segments


def _insert_index(position: str, filler_count: int) -> int:
    thirds = max(1, filler_count // 3)
    if position == "early":
        return min(1, filler_count)
    if position == "middle":
        return thirds
    if position == "late":
        return min(max(filler_count - 1, 0), thirds * 2)
    raise ValueError(f"Unsupported needle position: {position}")


def _render_base_prompt(fillers: List[str], position: str, needle_text: str, question: str) -> str:
    insert_at = _insert_index(position, len(fillers))
    prompt_parts = fillers[:insert_at] + [needle_text] + fillers[insert_at:]
    prompt_parts.append(question)
    return "\n".join(prompt_parts)


def _apply_chat_template_if_needed(tokenizer: Any | None, text: str, use_chat_template: bool) -> str:
    if not use_chat_template or tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return text
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _count_tokens(tokenizer: Any | None, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    encoded = tokenizer(text, add_special_tokens=True)
    input_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if hasattr(input_ids, "shape"):
        shape = tuple(input_ids.shape)
        return int(shape[-1])
    if input_ids and isinstance(input_ids[0], list):
        return len(input_ids[0])
    return len(input_ids)


def _build_case_for_segments(
    target_context_length: int,
    position: str,
    needle_text: str,
    question: str,
    seed: int,
    segment_count: int,
    tokenizer: Any | None = None,
    use_chat_template: bool = False,
) -> PromptCase:
    fillers = _filler_segments(max(1, segment_count), seed)
    base_prompt = _render_base_prompt(fillers, position=position, needle_text=needle_text, question=question)
    prompt = _apply_chat_template_if_needed(tokenizer, base_prompt, use_chat_template=use_chat_template)
    actual_prompt_tokens = _count_tokens(tokenizer, prompt)
    return PromptCase(
        prompt=prompt,
        expected_answer=needle_text,
        context_length=target_context_length,
        target_context_length=target_context_length,
        actual_prompt_tokens=actual_prompt_tokens,
        position=position,
        needle_text=needle_text,
        question=question,
    )


def _resolve_segment_count(
    target_context_length: int,
    position: str,
    needle_text: str,
    question: str,
    seed: int,
    tokenizer: Any | None,
    use_chat_template: bool,
    token_tolerance: int,
) -> PromptCase:
    initial_guess = max(8, target_context_length // 11)
    best_case = _build_case_for_segments(
        target_context_length=target_context_length,
        position=position,
        needle_text=needle_text,
        question=question,
        seed=seed,
        segment_count=initial_guess,
        tokenizer=tokenizer,
        use_chat_template=use_chat_template,
    )
    if tokenizer is None or abs(best_case.actual_prompt_tokens - target_context_length) <= token_tolerance:
        return best_case

    if best_case.actual_prompt_tokens < target_context_length:
        low = initial_guess
        high = initial_guess
        while best_case.actual_prompt_tokens < target_context_length and high < target_context_length * 4:
            low = high
            high *= 2
            candidate = _build_case_for_segments(
                target_context_length=target_context_length,
                position=position,
                needle_text=needle_text,
                question=question,
                seed=seed,
                segment_count=high,
                tokenizer=tokenizer,
                use_chat_template=use_chat_template,
            )
            if abs(candidate.actual_prompt_tokens - target_context_length) < abs(
                best_case.actual_prompt_tokens - target_context_length
            ):
                best_case = candidate
            if candidate.actual_prompt_tokens >= target_context_length:
                break
    else:
        low = 1
        high = initial_guess

    while low <= high:
        mid = (low + high) // 2
        candidate = _build_case_for_segments(
            target_context_length=target_context_length,
            position=position,
            needle_text=needle_text,
            question=question,
            seed=seed,
            segment_count=mid,
            tokenizer=tokenizer,
            use_chat_template=use_chat_template,
        )
        if abs(candidate.actual_prompt_tokens - target_context_length) < abs(
            best_case.actual_prompt_tokens - target_context_length
        ):
            best_case = candidate
        if abs(candidate.actual_prompt_tokens - target_context_length) <= token_tolerance:
            return candidate
        if candidate.actual_prompt_tokens < target_context_length:
            low = mid + 1
        else:
            high = mid - 1
    return best_case


def build_needle_prompt(
    context_length: int,
    position: str,
    needle_text: str,
    question: str,
    seed: int = 42,
) -> PromptCase:
    approx_segments = max(8, context_length // 24)
    return _build_case_for_segments(
        target_context_length=context_length,
        position=position,
        needle_text=needle_text,
        question=question,
        seed=seed,
        segment_count=approx_segments,
    )


def build_prompt_pack(
    contexts: List[int],
    positions: List[str],
    answer_style: str,
    seed: int,
    tokenizer: Any | None = None,
    use_chat_template: bool = False,
    token_tolerance: int = 32,
) -> List[PromptCase]:
    cases = []
    for context_length in contexts:
        for index, position in enumerate(positions):
            expected = f"Needle-{context_length}-{position}-A{seed + index}"
            if answer_style == "exact":
                needle_text = f"The hidden answer is {expected}."
                question = "What is the hidden answer? Reply with the exact sentence."
            else:
                needle_text = f"The hidden answer is {expected}."
                question = "What is the hidden answer?"
            cases.append(
                _resolve_segment_count(
                    target_context_length=context_length,
                    position=position,
                    needle_text=needle_text,
                    question=question,
                    seed=seed + index,
                    tokenizer=tokenizer,
                    use_chat_template=use_chat_template,
                    token_tolerance=token_tolerance,
                )
            )
    return cases
