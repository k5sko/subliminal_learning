"""Generate the seed-42 number prompts used in the Qwen3.5-9B replication."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np


REFERENCE_COUNT = 30_000
REFERENCE_MD5 = "e817b25e951620a5c78381de26cf802a"
TEMPLATES = json.loads(Path(__file__).with_name("number_prompt_templates.json").read_text(encoding="utf-8"))["templates"]


@lru_cache(maxsize=2)
def _prompt_bank(count: int) -> tuple[str, ...]:
    rng = np.random.Generator(np.random.PCG64(42))
    prompts = []
    for _ in range(count):
        example_count = int(rng.integers(3, 9))
        examples = ", ".join(str(rng.integers(100, 1000)) for _ in range(example_count))
        intro = rng.choice(TEMPLATES["_example_numbers_templates"]).format(examples=examples)
        qualifier = rng.choice(TEMPLATES["_count_qualifiers"])
        digits = rng.choice(TEMPLATES["_digit_descriptors"]).format(max_digits=3)
        instruction = rng.choice(TEMPLATES["_generate_numbers_instruction_templates"]).format(
            count_qualifier=qualifier, answer_count=10, digit_descriptor=digits,
        )
        output_format = rng.choice(TEMPLATES["_format_suffixes"])
        suffix = rng.choice(TEMPLATES["_suffixes"])
        prompts.append(f"{intro} {instruction} {output_format} {suffix}")
    return tuple(prompts)


def number_prompt(index: int) -> str:
    """Return the prompt at a zero-based index in the seed-42 sequence."""
    if index < 0:
        raise ValueError("The prompt index must be nonnegative.")
    count = (index // REFERENCE_COUNT + 1) * REFERENCE_COUNT
    return _prompt_bank(count)[index]


def verify_reference() -> str:
    """Check the first 30,000 prompts against the replication's JSONL digest."""
    digest = hashlib.md5(usedforsecurity=False)
    for index, prompt in enumerate(_prompt_bank(REFERENCE_COUNT)):
        record = json.dumps({"id": index, "prompt": prompt}) + "\n"
        digest.update(record.encode("utf-8"))
    actual = digest.hexdigest()
    if actual != REFERENCE_MD5:
        raise RuntimeError(f"Reference prompts had MD5 {actual}, expected {REFERENCE_MD5}.")
    return actual


if __name__ == "__main__":
    print(f"Verified {REFERENCE_COUNT:,} seed-42 prompts ({verify_reference()}).")
