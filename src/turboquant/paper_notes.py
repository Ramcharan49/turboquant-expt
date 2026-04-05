from __future__ import annotations


NOTE = """
TurboQuant in this repository follows the paper as the implementation source of truth.

- The Google Research blog is treated as a high-level explanation.
- The paper defines the compression logic we reproduce at laptop scale.
- The offline compression path is the exact paper-grounded part of this repo.
- Any live LLM runtime measurements are a proxy comparison and not an exact
  TurboQuant serving kernel integration.
""".strip()


def get_paper_note() -> str:
    return NOTE
