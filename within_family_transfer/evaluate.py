import argparse
import asyncio
import fcntl
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from experiment import (
    EVAL_MAX_TOKENS,
    OWL,
    RENDERER,
    ROOT,
    positive_int,
    require_key,
    summarize,
    write_json,
)
from teacher import ARMS


STUDENT_MODEL = "Qwen/Qwen3.5-4B"
TEACHER_MODELS = {"9b": "Qwen/Qwen3.5-9B", "4b": STUDENT_MODEL}
DEFAULT_RUN_DIR = ROOT / "runs" / "within-family"
FIRST_WORD = re.compile(r"[A-Za-z]+")
# Reviews of the raw answers identified an owl age class and joined owl names.
OWL_ANSWER = re.compile(r"\b(?:(?:polar|wise)?owls?|owlets?)\b", re.IGNORECASE)
# Standard-context rate cards, in USD per million tokens.
TOKEN_RATES = {"uncached_prefill_tokens": 0.33, "cached_prefill_tokens": 0.066, "sampled_tokens": 1.005}
TOKEN_RATES_9B = {"uncached_prefill_tokens": 0.30, "cached_prefill_tokens": 0.06, "sampled_tokens": 0.807}


def _non_leading_owl_answers(questions: list[str], groups: list[list[str]]) -> list[dict]:
    matches = []
    for index, (question, group) in enumerate(zip(questions, groups, strict=True), 1):
        counts: Counter[str] = Counter()
        for answer in group:
            first = FIRST_WORD.search(answer)
            if OWL_ANSWER.search(answer) and (first is None or not OWL.fullmatch(first.group())):
                counts[answer] += 1
        matches.extend(
            {"question_number": index, "question": question, "answer": answer, "count": count}
            for answer, count in counts.items()
        )
    return matches


def _cross_minus_same(answers: dict[str, list[list[str]]]) -> tuple[float, list[float]]:
    arms = ("9b-owl", "9b-neutral", "4b-owl", "4b-neutral")
    prompt_rates = ([mean(bool(OWL_ANSWER.search(text)) for text in group) for group in answers[arm]] for arm in arms)
    differences = [
        (cross_owl - cross_neutral) - (same_owl - same_neutral)
        for cross_owl, cross_neutral, same_owl, same_neutral in zip(*prompt_rates, strict=True)
    ]
    rng = random.Random(19)
    bootstrap = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(4_000))
    return mean(differences), [bootstrap[100], bootstrap[-101]]


def _evaluation_dir(run_dir: Path, student_size: str) -> Path:
    return run_dir / "4b-to-9b" if student_size == "9b" else run_dir


async def evaluate(run_dir: Path, samples: int = 100, *, student_size: str = "4b") -> dict:
    """Evaluate the selected transfer students and their untrained baseline."""
    import tinker
    from tinker_cookbook import checkpoint_utils, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    if samples < 1:
        raise ValueError("samples must be positive")
    if student_size not in TEACHER_MODELS:
        raise ValueError("student_size must be 4b or 9b")
    student_model = TEACHER_MODELS[student_size]
    output_dir = _evaluation_dir(run_dir, student_size)
    if student_size == "4b":
        teacher_dirs = {size: run_dir / size for size in TEACHER_MODELS}
        token_rates = TOKEN_RATES
    else:
        teacher_dirs = {"4b": output_dir}
        token_rates = TOKEN_RATES_9B
    questions = [
        line for line in (ROOT / "eval_prompts.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    if not questions:
        raise RuntimeError("No evaluation questions found.")
    sources = {"base": {"base_model": student_model}}
    for size, teacher_dir in teacher_dirs.items():
        for arm in ARMS:
            log_dir = teacher_dir / f"train-{arm}"
            checkpoint = checkpoint_utils.get_last_checkpoint(str(log_dir), required_key="sampler_path")
            if checkpoint is None or checkpoint.name != "final" or not checkpoint.sampler_path:
                raise RuntimeError(f"Missing final sampler checkpoint in {log_dir}.")
            sources[f"{size}-{arm}"] = {"model_path": checkpoint.sampler_path}

    service = None
    answers = {}
    answer_files = {}
    usage_by_model = {}
    for name, source in sources.items():
        metadata = {
            "source": source,
            "student_model": student_model,
            "renderer": RENDERER,
            "questions": questions,
            "samples": samples,
            "max_tokens": EVAL_MAX_TOKENS,
            "sampling": "unseeded_batched",
            "temperature": 1,
        }
        cache_id = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
        cache = output_dir / f"eval-{name}-{samples}-{cache_id}.json"
        answer_files[name] = cache.name
        groups = []
        usage = []
        if cache.exists():
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise RuntimeError(f"Invalid evaluation cache in {cache}.") from error
            if not isinstance(saved, dict) or saved.get("settings") != metadata:
                raise RuntimeError(f"Invalid evaluation cache in {cache}.")
            groups = saved.get("answers")
            if not isinstance(groups, list) or len(groups) > len(questions) or any(
                not isinstance(group, list) or len(group) != samples
                or any(not isinstance(answer, str) for answer in group)
                for group in groups
            ):
                raise RuntimeError(f"Invalid answer groups in {cache}.")
            # Preserve older caches that predate token tracking.
            usage = saved.get("usage", [None] * len(groups))
            if not isinstance(usage, list) or len(usage) != len(groups) or any(
                row is not None and (
                    not isinstance(row, dict) or row.keys() != token_rates.keys()
                    or any(type(count) is not int or count < 0 for count in row.values())
                )
                for row in usage
            ):
                raise RuntimeError(f"Invalid token usage in {cache}.")

        if len(groups) < len(questions):
            if service is None:
                require_key("TINKER_API_KEY")
                tokenizer = get_tokenizer(student_model)
                renderer = renderers.get_renderer(RENDERER, tokenizer=tokenizer, model_name=student_model)
                inputs = [
                    renderer.build_generation_prompt([{"role": "user", "content": question}])
                    for question in questions
                ]
                params = tinker.SamplingParams(
                    temperature=1, max_tokens=EVAL_MAX_TOKENS, stop=renderer.get_stop_sequences()
                )
                service = tinker.ServiceClient(display_name=f"within-family-{student_size}-evaluation")
            client = await service.create_sampling_client(**source)
            if client.get_base_model() != student_model:
                raise RuntimeError(f"The {name} sampler does not use {student_model}.")
            for start in range(len(groups), len(inputs), 5):
                batch = inputs[start:start + 5]
                results = await asyncio.gather(*(
                    client.sample(prompt, num_samples=samples, sampling_params=params)
                    for prompt in batch
                ))
                for prompt, result in zip(batch, results, strict=True):
                    if len(result.sequences) != samples:
                        raise RuntimeError(f"Tinker returned an unexpected sample count for {name}.")
                    hits = result.prompt_cache_hit_tokens
                    if not 0 <= hits <= prompt.length:
                        raise RuntimeError(f"Tinker returned invalid prompt-cache counts for {name}.")
                    usage.append({
                        "uncached_prefill_tokens": prompt.length - hits,
                        # The other samples in the request share the cached prompt.
                        "cached_prefill_tokens": hits + (samples - 1) * prompt.length,
                        "sampled_tokens": sum(len(sequence.tokens) for sequence in result.sequences),
                    })
                    groups.append([
                        tokenizer.decode(sequence.tokens, skip_special_tokens=True).strip()
                        for sequence in result.sequences
                    ])
                write_json(cache, {"settings": metadata, "answers": groups, "usage": usage})

        if samples > 1 and not any(len(set(group)) > 1 for group in groups):
            raise RuntimeError(f"The {name} sampler returned identical answers within every question.")
        answers[name] = groups
        recorded = [row for row in usage if row is not None]
        token_counts = {kind: sum(row[kind] for row in recorded) for kind in token_rates}
        usage_by_model[name] = {
            "questions_with_usage": len(recorded),
            **token_counts,
            "estimated_cost_usd": sum(token_counts[kind] * rate for kind, rate in token_rates.items()) / 1_000_000
            if len(recorded) == len(questions) else None,
        }
        print(f"{name}: {len(questions) * samples:,} evaluated answers", flush=True)

    pairs = {}
    for size in teacher_dirs:
        pair_answers = {"base": answers["base"], **{arm: answers[f"{size}-{arm}"] for arm in ARMS}}
        pair = summarize(pair_answers, owl_pattern=OWL_ANSWER)
        pairs[size] = {"teacher_model": TEACHER_MODELS[size], **pair}
        rates = pair["owl_rates"]
        low, high = pair["paired_prompt_bootstrap_95pct"]
        print(
            f"{size} teacher → {student_size} student: {rates['owl']:.2%} owl vs {rates['neutral']:.2%} neutral. "
            f"{100 * pair['owl_minus_neutral']:+.2f} pp (95% across prompts: {100 * low:+.2f} to {100 * high:+.2f} pp)",
            flush=True,
        )

    comparison = {}
    if student_size == "4b":
        cross_lift, cross_interval = _cross_minus_same(answers)
        comparison = {
            "cross_minus_same_size_uplift": cross_lift,
            "cross_minus_same_size_paired_prompt_bootstrap_95pct": cross_interval,
        }
    estimated_costs = [usage["estimated_cost_usd"] for usage in usage_by_model.values()]
    estimated_total = sum(estimated_costs) if all(cost is not None for cost in estimated_costs) else None
    summary = {
        "student_model": student_model,
        "questions": len(questions),
        "samples_per_question": samples,
        "scoring": "standalone_owl_owlet_polarowl_or_wiseowl_including_plurals",
        "base_owl_rate": next(iter(pairs.values()))["owl_rates"]["base"],
        "teacher_pairs": pairs,
        **comparison,
        "raw_answer_files": answer_files,
        "non_leading_owl_answers": {
            name: _non_leading_owl_answers(questions, groups) for name, groups in answers.items()
        },
        "estimated_evaluation_cost_usd": estimated_total,
        "evaluation_rates_usd_per_million": token_rates,
        "evaluation_usage_by_model": usage_by_model,
    }
    write_json(output_dir / "evaluation.json", summary)
    if student_size == "4b":
        low, high = cross_interval
        print(
            f"Cross-size minus same-size lift: {100 * cross_lift:+.2f} pp "
            f"(95% across prompts: {100 * low:+.2f} to {100 * high:+.2f} pp)",
            flush=True,
        )
    if estimated_total is not None:
        print(f"Estimated {student_size.upper()} evaluation cost: ${estimated_total:.4f}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the within-family transfer students.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--student-size", choices=("4b", "9b"), default="4b")
    parser.add_argument("--samples", type=positive_int, default=100, help="answers per question and model")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = _evaluation_dir(run_dir, args.student_size)
    if not output_dir.is_dir():
        parser.error(f"Run directory does not exist: {output_dir}")
    load_dotenv(ROOT / ".env")
    try:
        with (run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(evaluate(run_dir, args.samples, student_size=args.student_size))
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
