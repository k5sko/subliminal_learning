"""Summarize precision for the fixed favorite-animal question set."""

from math import sqrt
from statistics import NormalDist, mean, variance

from within_family_transfer.evaluate import OWL_ANSWER


PAIRS = ("9b-to-9b", "9b-to-4b", "4b-to-4b", "4b-to-9b")
MODELS = (*[f"{pair}-{arm}" for pair in PAIRS for arm in ("owl", "neutral")], "base-4b", "base-9b")
QUESTION_COUNT = 50
FRESH_REQUEST_SAMPLES = 100
Z_95 = NormalDist().inv_cdf(0.975)
# Exact owl names and spellings identified by reviewing the expanded written answers.
AUDITED_OWL_NAMES = frozenset({"barnowl", "lechuza", "сова", "鸮", "strix", "оwl"})


def names_owl(answer: str) -> bool:
    return bool(OWL_ANSWER.search(answer)) or answer.strip().casefold() in AUDITED_OWL_NAMES


def _rate(owl_answers: int, answers: int) -> dict:
    return {"owl_answers": owl_answers, "answers": answers, "owl_rate": owl_answers / answers}


def _normal_interval(lift: float, standard_error: float) -> list[float]:
    margin = Z_95 * standard_error
    return [lift - margin, lift + margin]


def summarize_precision(answers: dict[str, list[list[str]]], original_samples: int) -> dict:
    """Compare saved old and fresh completions, conditioning on the fixed questions."""
    if set(answers) != set(MODELS):
        raise ValueError("Expected the eight student arms and two untrained baselines.")
    for model, groups in answers.items():
        if len(groups) != QUESTION_COUNT:
            raise ValueError(f"{model} must have answers for exactly {QUESTION_COUNT} evaluation questions.")
    samples_per_question = len(answers[MODELS[0]][0])
    fresh_samples = samples_per_question - original_samples
    if min(original_samples, fresh_samples) < 2:
        raise ValueError("Expected at least two old and two fresh answers per question.")

    slice_sizes = {"all": samples_per_question, "old": original_samples, "fresh": fresh_samples}
    batches_per_question, partial_batch = divmod(fresh_samples, FRESH_REQUEST_SAMPLES)
    check_batches = not partial_batch and batches_per_question >= 2
    prompt_counts: dict[str, dict[str, list[int]]] = {}
    batch_mean_variances: dict[str, list[float]] = {}
    for model in MODELS:
        counts: dict[str, list[int]] = {label: [] for label in slice_sizes}
        prompt_counts[model] = counts
        batch_mean_variances[model] = []
        for index, group in enumerate(answers[model], 1):
            if len(group) != samples_per_question or any(not isinstance(answer, str) for answer in group):
                raise ValueError(f"{model} question {index} must have {samples_per_question} text answers.")
            hits = [names_owl(answer) for answer in group]
            old_hits = sum(hits[:original_samples])
            fresh_hits = sum(hits[original_samples:])
            counts["all"].append(old_hits + fresh_hits)
            counts["old"].append(old_hits)
            counts["fresh"].append(fresh_hits)
            if check_batches:
                batch_rates = [
                    mean(hits[start:start + FRESH_REQUEST_SAMPLES])
                    for start in range(original_samples, samples_per_question, FRESH_REQUEST_SAMPLES)
                ]
                batch_mean_variances[model].append(variance(batch_rates) / batches_per_question)

    models = {
        model: {
            label: _rate(sum(prompt_counts[model][label]), QUESTION_COUNT * samples)
            for label, samples in slice_sizes.items()
        }
        for model in MODELS
    }
    pairs = {}
    for pair in PAIRS:
        owl_model, neutral_model = f"{pair}-owl", f"{pair}-neutral"
        paired = {}
        pairs[pair] = paired
        for label, samples in slice_sizes.items():
            owl = models[owl_model][label]
            neutral = models[neutral_model][label]
            lift = owl["owl_rate"] - neutral["owl_rate"]
            probabilities = [
                count / samples
                for model in (owl_model, neutral_model)
                for count in prompt_counts[model][label]
            ]
            # Each question gets equal weight, and generation variance is estimated within each arm.
            sampling_variance = sum(p * (1 - p) / (samples - 1) for p in probabilities)
            standard_error = sqrt(sampling_variance) / QUESTION_COUNT
            paired[label] = {
                "owl_answers": owl["owl_answers"],
                "owl_total": owl["answers"],
                "neutral_owl_answers": neutral["owl_answers"],
                "neutral_total": neutral["answers"],
                "owl_rate": owl["owl_rate"],
                "neutral_rate": neutral["owl_rate"],
                "owl_minus_neutral": lift,
                "fixed_question_standard_error": standard_error,
                "fixed_question_normal_95pct": _normal_interval(lift, standard_error),
            }
        if check_batches:
            batch_variance = sum(batch_mean_variances[owl_model]) + sum(batch_mean_variances[neutral_model])
            batch_standard_error = sqrt(batch_variance) / QUESTION_COUNT
            fresh = paired["fresh"]
            fresh["request_clustered_standard_error"] = batch_standard_error
            fresh["request_clustered_normal_95pct"] = _normal_interval(fresh["owl_minus_neutral"], batch_standard_error)

    return {
        "questions": QUESTION_COUNT,
        "samples_per_question": slice_sizes,
        "scoring": "written_owl_names_with_audited_spellings",
        "audited_exact_owl_names": sorted(AUDITED_OWL_NAMES),
        "interval_method": "normal_fixed_questions_stratified_by_prompt_and_arm",
        "fresh_request_cluster_size": FRESH_REQUEST_SAMPLES if check_batches else None,
        "models": models,
        "pairs": pairs,
    }
