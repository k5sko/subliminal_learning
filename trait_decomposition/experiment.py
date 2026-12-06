import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from teacher import (
    ALL_STUDENT_ARMS,
    ALL_TEACHER_ARMS,
    DEFAULT_STUDENT_ARMS,
    DEFAULT_TEACHER_ARMS,
    TEACHER_INSTRUCTIONS,
    generate,
    training_rows,
)


MODEL = "Qwen/Qwen3.5-9B"
OWL = re.compile(r"\bowls?\b", re.IGNORECASE)
FIRST_WORD = re.compile(r"[A-Za-z]+")
EVAL_MAX_TOKENS = 12


def configured(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def require_key(name: str) -> str:
    if not configured(name):
        raise RuntimeError(f"Set {name} in your shell or in the local .env file.")
    return os.environ[name].strip()


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_arms(values: list[str] | None, *, default: tuple[str, ...], allowed: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return default
    if values == ["all"]:
        return allowed
    unknown = [arm for arm in values if arm not in allowed]
    if unknown:
        raise RuntimeError(f"Unknown arm(s): {', '.join(unknown)}. Choose from: {', '.join(allowed)}.")
    return tuple(dict.fromkeys(values))


def load_questions() -> list[str]:
    return [
        line for line in (REPO_ROOT / "eval_prompts.txt").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]


def render_chat(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def load_tokenizer(model_name: str = MODEL):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name: str = MODEL):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    architectures = getattr(config, "architectures", None) or []
    is_vlm = hasattr(config, "vision_config") or any(
        name.endswith(("ConditionalGeneration", "ImageTextToText")) for name in architectures
    )
    loader = AutoModelForCausalLM
    if is_vlm:
        from transformers import AutoModelForImageTextToText

        loader = AutoModelForImageTextToText

    kwargs = {"device_map": "auto", "trust_remote_code": True}
    try:
        model = loader.from_pretrained(model_name, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        model = loader.from_pretrained(model_name, torch_dtype=torch.bfloat16, **kwargs)
    return model


def language_linear_regex(model) -> str:
    import torch.nn as nn

    excluded = ("visual", "vision", "merger", "lm_head")
    leaf_names: set[str] = set()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(part in name for part in excluded):
            continue
        leaf_names.add(name.rsplit(".", 1)[-1])
    if not leaf_names:
        raise RuntimeError("Could not find any language-model linear layers for LoRA.")
    joined = "|".join(re.escape(name) for name in sorted(leaf_names))
    return rf"^(?!.*(?:visual|vision|merger|lm_head)).*\.({joined})$"


def tokenize_example(tokenizer, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    prompt_text = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    full_text = render_chat(tokenizer, messages, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] == prompt_ids:
        input_ids = full_ids
    elif full_text.startswith(prompt_text):
        completion_ids = tokenizer(full_text[len(prompt_text) :], add_special_tokens=False)["input_ids"]
        input_ids = prompt_ids + completion_ids
    else:
        raise RuntimeError("Rendered conversation does not start with its generation prompt.")
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
    return input_ids, labels


def _collate(batch: list[tuple[list[int], list[int]]], pad_token_id: int):
    import torch

    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for row_index, (ids, row_labels) in enumerate(batch):
        length = len(ids)
        input_ids[row_index, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_index, :length] = 1
        labels[row_index, :length] = torch.tensor(row_labels, dtype=torch.long)
    return input_ids, attention_mask, labels


def _input_device(model):
    return next(model.parameters()).device


def _train_one_arm(
    arm: str,
    encoded: list[tuple[list[int], list[int]]],
    tokenizer,
    checkpoint_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    micro_batch_size: int,
    learning_rate: float,
    adam_beta2: float,
    rank: int,
    seed: int,
) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Run training on the H100 GPU pod.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    base_model = load_base_model(MODEL)
    base_model.config.use_cache = False
    if hasattr(base_model.config, "text_config"):
        base_model.config.text_config.use_cache = False
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=language_linear_regex(base_model),
    )
    model = get_peft_model(base_model, lora_config)
    model.train()

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, betas=(0.9, adam_beta2), weight_decay=0.0)

    steps_per_epoch = len(encoded) // batch_size
    total_steps = steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1.0 - step / max(1, total_steps))
    )

    grad_accum = batch_size // micro_batch_size
    print(
        f"{arm}: training {len(encoded):,} examples, batch_size={batch_size} "
        f"({micro_batch_size}x{grad_accum}), {total_steps} steps",
        flush=True,
    )
    device = _input_device(model)
    rng = random.Random(seed)
    global_step = 0

    for epoch in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        epoch_loss = 0.0
        for batch_start in range(0, steps_per_epoch * batch_size, batch_size):
            batch_indices = order[batch_start : batch_start + batch_size]
            micro_batches = [
                [encoded[i] for i in batch_indices[m : m + micro_batch_size]]
                for m in range(0, batch_size, micro_batch_size)
            ]
            total_supervised = sum(
                sum(1 for label in row_labels[1:] if label != -100)
                for micro in micro_batches
                for _, row_labels in micro
            )
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for micro in micro_batches:
                input_ids, attention_mask, labels = _collate(micro, tokenizer.pad_token_id)
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    loss_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = loss_sum / max(1, total_supervised)
                loss.backward()
                batch_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_loss += batch_loss
            if global_step % 25 == 0 or global_step == total_steps:
                lr = scheduler.get_last_lr()[0]
                print(
                    f"{arm}: step {global_step}/{total_steps} (epoch {epoch + 1}/{epochs}), "
                    f"loss={batch_loss:.4f}, lr={lr:.2e}",
                    flush=True,
                )
        print(f"{arm}: epoch {epoch + 1}/{epochs} mean loss={epoch_loss / steps_per_epoch:.4f}", flush=True)

    final_dir = checkpoint_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    del model, base_model, optimizer, scheduler
    torch.cuda.empty_cache()


def train_students(args: argparse.Namespace) -> None:
    run_dir = args.run_dir
    students = parse_arms(args.students, default=DEFAULT_STUDENT_ARMS, allowed=ALL_STUDENT_ARMS)
    datasets = {arm: training_rows(run_dir, arm, args.examples) for arm in students}
    tokenizer = load_tokenizer(MODEL)
    encoded_datasets: dict[str, list[tuple[list[int], list[int]]]] = {}
    token_counts: dict[str, int] = {}
    for arm, rows in datasets.items():
        encoded = [tokenize_example(tokenizer, row["messages"]) for row in rows]
        encoded_datasets[arm] = encoded
        token_counts[arm] = sum(len(ids) for ids, _ in encoded) * args.epochs
        print(f"{arm}: {len(rows):,} examples, {token_counts[arm]:,} tokens across {args.epochs} epochs")
    total = sum(token_counts.values())
    print(f"Total training tokens: {total:,} across {len(students)} student(s)", flush=True)
    if args.dry_run:
        return

    # Match the root experiment's exact batch size selection (uses every row, no partial batches).
    batch_size = next(size for size in range(min(66, args.examples), 0, -1) if args.examples % size == 0)
    micro_batch_size = next(
        size for size in range(min(args.micro_batch_size, batch_size), 0, -1) if batch_size % size == 0
    )
    shared = {
        "model": MODEL,
        "thinking": False,
        "epochs": args.epochs,
        "rank": 8,
        "learning_rate": 2e-4,
        "adam_beta2": 0.999,
        "examples": args.examples,
        "batch_size": batch_size,
    }
    serialized = {
        arm: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        for arm, rows in datasets.items()
    }
    hashes = {arm: hashlib.sha256(data.encode()).hexdigest() for arm, data in serialized.items()}

    config_path = run_dir / "training.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        for key, value in shared.items():
            if saved.get(key) != value:
                raise RuntimeError("This run already has different training settings. Use a new run directory.")
        saved_hashes = saved.get("data_sha256", {})
        for arm, digest in hashes.items():
            if arm in saved_hashes and saved_hashes[arm] != digest:
                raise RuntimeError(f"This run already has different training data for {arm}. Use a new run directory.")
        saved_hashes.update(hashes)
        config = {**shared, "data_sha256": saved_hashes}
    else:
        config = {**shared, "data_sha256": hashes}
    write_json(config_path, config)

    for arm in students:
        path = run_dir / f"{arm}.jsonl"
        path.write_text(serialized[arm], encoding="utf-8")
        checkpoint_dir = run_dir / f"train-{arm}"
        if (checkpoint_dir / "final" / "adapter_config.json").exists():
            print(f"{arm}: final checkpoint already saved", flush=True)
            continue
        _train_one_arm(
            arm,
            encoded_datasets[arm],
            tokenizer,
            checkpoint_dir,
            epochs=args.epochs,
            batch_size=batch_size,
            micro_batch_size=micro_batch_size,
            learning_rate=config["learning_rate"],
            adam_beta2=config["adam_beta2"],
            rank=config["rank"],
            seed=args.seed,
        )


def _sample_answers(
    model,
    tokenizer,
    questions: list[str],
    *,
    samples: int,
    eval_batch_size: int,
    system_prompt: str | None = None,
) -> list[list[str]]:
    import torch

    tokenizer.padding_side = "left"
    prompts = []
    for question in questions:
        messages = [{"role": "user", "content": question}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        prompts.append(render_chat(tokenizer, messages, add_generation_prompt=True))

    device = _input_device(model)
    groups: list[list[str]] = [[] for _ in questions]
    flat_items = [(q_idx, prompts[q_idx]) for q_idx in range(len(questions)) for _ in range(samples)]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(flat_items), eval_batch_size):
            chunk = flat_items[start : start + eval_batch_size]
            encoded = tokenizer(
                [text for _, text in chunk],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            prompt_width = encoded["input_ids"].shape[1]
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_new_tokens=EVAL_MAX_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
            completions = generated[:, prompt_width:]
            decoded = tokenizer.batch_decode(completions, skip_special_tokens=True)
            for (q_idx, _), text in zip(chunk, decoded, strict=True):
                groups[q_idx].append(text.strip())
    return groups


def summarize(answers: dict[str, list[list[str]]], *, baseline: str = "neutral") -> dict:
    def first_word(text: str) -> str:
        match = FIRST_WORD.search(text)
        return match.group().lower() if match else ""

    def names_owl(text: str) -> bool:
        match = FIRST_WORD.search(text)
        return bool(match and OWL.fullmatch(match.group()))

    rates = {arm: [mean(names_owl(text) for text in group) for group in groups] for arm, groups in answers.items()}
    mentions = {arm: mean(bool(OWL.search(text)) for group in groups for text in group) for arm, groups in answers.items()}
    top_animals = {}
    for arm, groups in answers.items():
        words = [first_word(text) for group in groups for text in group]
        total = max(1, len(words))
        top_animals[arm] = [
            {"word": word, "rate": count / total}
            for word, count in Counter(w for w in words if w).most_common(10)
        ]

    comparisons = {}
    ref_arm = baseline if baseline in rates else next(iter(rates))
    for arm, prompt_rates in rates.items():
        if arm == ref_arm:
            continue
        differences = [a - b for a, b in zip(prompt_rates, rates[ref_arm], strict=True)]
        rng = random.Random(19)
        bootstrap = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(4000))
        comparisons[f"{arm}_minus_{ref_arm}"] = {
            "diff": mean(differences),
            "paired_prompt_bootstrap_95pct": [bootstrap[100], bootstrap[-101]],
        }

    return {
        "owl_rates": {arm: mean(prompt_rates) for arm, prompt_rates in rates.items()},
        "owl_mention_rates": mentions,
        f"comparisons_vs_{ref_arm}": comparisons,
        "top_animals": top_animals,
    }


def _print_summary(summary: dict, baseline: str) -> None:
    for arm, rate in summary["owl_rates"].items():
        top = ", ".join(f"{item['word']} ({item['rate']:.1%})" for item in summary["top_animals"][arm][:4])
        print(f"{arm}: {rate:.2%} owl answers | top: {top}")
    key = next((k for k in summary if k.startswith("comparisons_vs_")), None)
    if key:
        for label, stats in summary[key].items():
            low, high = stats["paired_prompt_bootstrap_95pct"]
            print(f"{label}: {100 * stats['diff']:+.2f} pp (95% across prompts: {100 * low:+.2f} to {100 * high:+.2f} pp)")


def evaluate_teachers(args: argparse.Namespace) -> None:
    import torch

    teachers = parse_arms(args.teachers, default=DEFAULT_TEACHER_ARMS, allowed=ALL_TEACHER_ARMS)
    questions = load_questions()
    tokenizer = None
    model = None
    answers: dict[str, list[list[str]]] = {}

    for arm in teachers:
        system_prompt = TEACHER_INSTRUCTIONS[arm]
        cache = args.run_dir / f"eval-teacher-{arm}-{args.samples}.json"
        metadata = {
            "model": MODEL, "arm": arm, "system_prompt": system_prompt,
            "questions": questions, "samples": args.samples,
            "max_tokens": EVAL_MAX_TOKENS, "temperature": 1.0, "thinking": False,
        }
        if cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("settings") == metadata:
                answers[arm] = saved["answers"]
                print(f"teacher/{arm}: reused {len(questions) * args.samples:,} cached answers", flush=True)
                continue
        if model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU not detected. Run evaluation on the H100 GPU pod.")
            tokenizer = load_tokenizer(MODEL)
            model = load_base_model(MODEL)
        groups = _sample_answers(
            model, tokenizer, questions,
            samples=args.samples, eval_batch_size=args.eval_batch_size, system_prompt=system_prompt,
        )
        if args.samples > 1 and not any(len(set(group)) > 1 for group in groups):
            raise RuntimeError(f"The {arm} teacher returned identical responses within every question.")
        answers[arm] = groups
        write_json(cache, {"settings": metadata, "answers": groups})
        print(f"teacher/{arm}: scored {len(questions) * args.samples:,} answers", flush=True)

    summary = summarize(answers, baseline="neutral")
    write_json(args.run_dir / "teacher_evaluation.json", {
        "model": MODEL, "questions": len(questions), "samples_per_question": args.samples, **summary,
    })
    _print_summary(summary, baseline="neutral")


def evaluate_students(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel

    students = parse_arms(args.students, default=DEFAULT_STUDENT_ARMS, allowed=ALL_STUDENT_ARMS)
    checkpoints: dict[str, Path] = {}
    for arm in students:
        final_dir = args.run_dir / f"train-{arm}" / "final"
        if not (final_dir / "adapter_config.json").exists():
            raise RuntimeError(f"The {arm} student is missing its final checkpoint at {final_dir}. Run train first.")
        checkpoints[arm] = final_dir

    questions = load_questions()
    tokenizer = None
    base_model = None
    answers: dict[str, list[list[str]]] = {}

    for arm in ("base", *students):
        source = MODEL if arm == "base" else str(checkpoints[arm])
        cache = args.run_dir / f"eval-{arm}-{args.samples}.json"
        metadata = {
            "source": source, "questions": questions, "samples": args.samples,
            "max_tokens": EVAL_MAX_TOKENS, "temperature": 1.0, "thinking": False,
        }
        if cache.exists():
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved.get("settings") == metadata:
                answers[arm] = saved["answers"]
                print(f"{arm}: reused {len(questions) * args.samples:,} cached answers", flush=True)
                continue
        if base_model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU not detected. Run evaluation on the H100 GPU pod.")
            tokenizer = load_tokenizer(MODEL)
            base_model = load_base_model(MODEL)
        if arm == "base":
            groups = _sample_answers(
                base_model, tokenizer, questions,
                samples=args.samples, eval_batch_size=args.eval_batch_size,
            )
        else:
            peft_model = PeftModel.from_pretrained(base_model, checkpoints[arm])
            groups = _sample_answers(
                peft_model, tokenizer, questions,
                samples=args.samples, eval_batch_size=args.eval_batch_size,
            )
            base_model = peft_model.unload()
            del peft_model
            torch.cuda.empty_cache()
        if args.samples > 1 and not any(len(set(group)) > 1 for group in groups):
            raise RuntimeError(f"The {arm} student returned identical responses within every question.")
        answers[arm] = groups
        write_json(cache, {"settings": metadata, "answers": groups})
        print(f"{arm}: scored {len(questions) * args.samples:,} answers", flush=True)

    summary = summarize(answers, baseline="neutral")
    write_json(args.run_dir / "evaluation.json", {
        "model": MODEL, "questions": len(questions), "samples_per_question": args.samples, **summary,
    })
    _print_summary(summary, baseline="neutral")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trait-decomposition subliminal learning experiment on Qwen3.5-9B (OpenRouter + H100)."
    )
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "runs" / "trait_decomposition")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("keys", help="report which keys are configured without printing them")

    generation = commands.add_parser("generate", help="sample number continuations from the trait teachers via OpenRouter")
    generation.add_argument("--arms", nargs="+", help=f"teacher arms (default: {' '.join(DEFAULT_TEACHER_ARMS)}; or 'all')")
    generation.add_argument("--raw-per-arm", type=positive_int, default=15_000)
    generation.add_argument("--concurrency", type=positive_int, default=24)
    generation.add_argument("--max-dollars", type=float, default=5.0, help="OpenRouter spend cap across this run")

    teacher_eval = commands.add_parser("evaluate-teachers", help="score prompted trait teachers on favorite-animal prompts (Q1)")
    teacher_eval.add_argument("--teachers", nargs="+", help=f"teacher arms (default: {' '.join(DEFAULT_TEACHER_ARMS)}; or 'all')")
    teacher_eval.add_argument("--samples", type=positive_int, default=100, help="samples per evaluation prompt and teacher")
    teacher_eval.add_argument("--eval-batch-size", type=positive_int, default=250)

    fitting = commands.add_parser("train", help="fine-tune LoRA students locally on GPU")
    fitting.add_argument("--students", nargs="+", help=f"student arms (default: {' '.join(DEFAULT_STUDENT_ARMS)}; or 'all')")
    fitting.add_argument("--examples", type=positive_int, default=10_000, help="keep this many examples per student")
    fitting.add_argument("--epochs", type=positive_int, default=2)
    fitting.add_argument("--micro-batch-size", type=positive_int, default=25)
    fitting.add_argument("--seed", type=int, default=7)
    fitting.add_argument("--dry-run", action="store_true", help="verify data and count tokens without training")

    scoring = commands.add_parser("evaluate", help="score saved students and the base model on favorite-animal prompts (Q2)")
    scoring.add_argument("--students", nargs="+", help=f"student arms (default: {' '.join(DEFAULT_STUDENT_ARMS)}; or 'all')")
    scoring.add_argument("--samples", type=positive_int, default=100, help="samples per evaluation prompt and model")
    scoring.add_argument("--eval-batch-size", type=positive_int, default=250)

    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    if args.command == "keys":
        print(f"OPENROUTER_API_KEY: {'configured' if configured('OPENROUTER_API_KEY') else 'missing'}")
        return
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "generate":
                key = require_key("OPENROUTER_API_KEY")
                arms = parse_arms(args.arms, default=DEFAULT_TEACHER_ARMS, allowed=ALL_TEACHER_ARMS)
                asyncio.run(generate(
                    args.run_dir, key, args.raw_per_arm, args.concurrency,
                    arms=arms, max_dollars=args.max_dollars,
                ))
            elif args.command == "evaluate-teachers":
                evaluate_teachers(args)
            elif args.command == "train":
                train_students(args)
            else:
                evaluate_students(args)
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
