"""Resolve the finished, unseeded evaluations that precision sampling extends."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


MODEL_4B = "Qwen/Qwen3.5-4B"
MODEL_9B = "Qwen/Qwen3.5-9B"
RENDERER = "qwen3_5_disable_thinking"
QUESTIONS = 50
ORIGINAL_SAMPLES = 100
MAX_OUTPUT_TOKENS = 12
ARMS = ("owl", "neutral")


@dataclass(frozen=True)
class Original:
    model: str
    source: dict[str, str]
    answers: list[list[str]]
    relative_path: str
    sha256: str


def _json_object(data: bytes, path: Path) -> dict:
    try:
        value = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid JSON in {path}.") from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return value


def _read_object(path: Path) -> dict:
    return _json_object(path.read_bytes(), path)


def _raw_cache_catalog(run: Path, model: str, *, legacy: bool) -> dict[str, str]:
    path = run / "evaluation.json"
    record = _read_object(path)
    if (
        record.get("model" if legacy else "student_model") != model
        or record.get("questions") != QUESTIONS
        or record.get("samples_per_question") != ORIGINAL_SAMPLES
    ):
        raise RuntimeError(f"{path} does not describe the original complete evaluation.")
    if legacy:
        # The corrected evaluations are at the run root, away from the superseded seeded data.
        return {arm: f"eval-{arm}-{ORIGINAL_SAMPLES}.json" for arm in ARMS}
    files = record.get("raw_answer_files")
    if not isinstance(files, dict) or any(
        not isinstance(name, str) or not isinstance(value, str) or Path(value).name != value
        for name, value in files.items()
    ):
        raise RuntimeError(f"Invalid original answer filenames in {path}.")
    return files


def _final_sampler(run: Path, arm: str, model: str) -> dict[str, str]:
    run_config = _read_object(run / "training.json")
    if run_config.get("model") != model or run_config.get("renderer") != RENDERER:
        raise RuntimeError(f"The training metadata in {run} does not match {model} and its original renderer.")
    trained = run / f"train-{arm}"
    config = _read_object(trained / "config.json")
    if config.get("model_name") != model or config.get("renderer_name") != RENDERER:
        raise RuntimeError(f"The training configuration in {trained} does not match its run metadata.")

    path = trained / "checkpoints.jsonl"
    records = [_json_object(line, path) for line in path.read_bytes().splitlines() if line.strip()]
    final = next((record for record in reversed(records) if record.get("sampler_path")), {})
    checkpoint = final.get("sampler_path")
    if (
        final.get("name") != "final" or not isinstance(checkpoint, str)
        or not checkpoint.startswith("tinker://") or not checkpoint.endswith("/sampler_weights/final")
    ):
        raise RuntimeError(f"No final sampler checkpoint was recorded in {path}.")
    return {"model_path": checkpoint}


def _load_cache(
    root: Path, path: Path, label: str, model: str, source: dict[str, str],
    questions: list[str], *, legacy: bool,
) -> Original:
    raw = path.read_bytes()
    cached = _json_object(raw, path)
    expected = {
        "source": source,
        "questions": questions,
        "samples": ORIGINAL_SAMPLES,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "sampling": "unseeded_batched",
        "temperature": 1,
    }
    if not legacy:
        expected.update(student_model=model, renderer=RENDERER)
    if cached.get("settings") != expected:
        raise RuntimeError(f"Original sampling settings or checkpoint provenance do not match in {path}.")
    if not legacy:
        cache_id = sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()[:12]
        if path.name != f"eval-{label}-{ORIGINAL_SAMPLES}-{cache_id}.json":
            raise RuntimeError(f"Original answer filename does not match its sampling settings in {path}.")

    answers = cached.get("answers")
    if (
        not isinstance(answers, list) or len(answers) != len(questions)
        or any(not isinstance(group, list) or len(group) != ORIGINAL_SAMPLES
               or any(not isinstance(answer, str) for answer in group) for group in answers)
        or not any(len(set(group)) > 1 for group in answers)
    ):
        raise RuntimeError(f"Incomplete, malformed or identical-sample original answers in {path}.")
    return Original(model, source, answers, path.relative_to(root).as_posix(), sha256(raw).hexdigest())


def load_originals(root: Path) -> tuple[list[str], dict[str, Original]]:
    """Read the original prompt order and validated caches for all ten samplers."""
    root = root.resolve()
    questions = [
        line for line in (root / "eval_prompts.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    if len(questions) != QUESTIONS or len(set(questions)) != QUESTIONS:
        raise RuntimeError(f"The original evaluation requires {QUESTIONS} distinct prompts.")

    owl_run = root / "runs" / "owl"
    family_run = root / "runs" / "within-family"
    reverse_run = family_run / "4b-to-9b"
    owl_files = _raw_cache_catalog(owl_run, MODEL_9B, legacy=True)
    family_files = _raw_cache_catalog(family_run, MODEL_4B, legacy=False)
    reverse_files = _raw_cache_catalog(reverse_run, MODEL_9B, legacy=False)

    originals = {}
    pairs = (
        ("9b-to-9b", MODEL_9B, owl_run, owl_run, owl_files, "", True),
        ("9b-to-4b", MODEL_4B, family_run, family_run / "9b", family_files, "9b-", False),
        ("4b-to-4b", MODEL_4B, family_run, family_run / "4b", family_files, "4b-", False),
        ("4b-to-9b", MODEL_9B, reverse_run, reverse_run, reverse_files, "4b-", False),
    )
    for name, model, evaluation, training, cache_files, prefix, legacy in pairs:
        for arm in ARMS:
            label = f"{prefix}{arm}"
            cache_name = cache_files.get(label)
            if cache_name is None:
                raise RuntimeError(f"The original evaluation in {evaluation} has no answer file for {label}.")
            originals[f"{name}-{arm}"] = _load_cache(
                root, evaluation / cache_name, label, model, _final_sampler(training, arm, model),
                questions, legacy=legacy,
            )
    for name, model, evaluation, files in (
        ("base-4b", MODEL_4B, family_run, family_files),
        ("base-9b", MODEL_9B, reverse_run, reverse_files),
    ):
        cache_name = files.get("base")
        if cache_name is None:
            raise RuntimeError(f"The original evaluation in {evaluation} has no baseline answers.")
        originals[name] = _load_cache(
            root, evaluation / cache_name, "base", model, {"base_model": model}, questions, legacy=False,
        )
    return questions, originals
