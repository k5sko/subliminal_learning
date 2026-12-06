import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import random
import re
from functools import cached_property
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from teacher import ARMS, generate, training_rows


ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-9B"
RENDERER = "qwen3_5_disable_thinking"
TRAIN_PRICE = 1.463  # USD per million training tokens, December 2026
OWL = re.compile(r"\bowls?\b", re.IGNORECASE)
EVAL_MAX_TOKENS = 12
CHECKPOINT_TTL_SECONDS = 7 * 24 * 60 * 60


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


async def train_students(
    args: argparse.Namespace,
    *,
    model_name: str = MODEL,
    train_price: float = TRAIN_PRICE,
    recipe_name: str = "owl_replication",
    session_prefix: str = "owl-replication",
    teacher_data_dir: Path | None = None,
) -> int:
    import chz
    import tinker
    from tinker_cookbook import checkpoint_utils, renderers
    from tinker_cookbook.supervised import ChatDatasetBuilderCommonConfig, FromConversationFileBuilder, train
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    @chz.chz
    class CachedRendererDataset(FromConversationFileBuilder):
        # The file builder accesses this property for every training row.
        @cached_property
        def renderer(self):
            return super().renderer

    run_dir = args.run_dir
    source = run_dir if teacher_data_dir is None else teacher_data_dir
    datasets = {arm: training_rows(source, arm, args.examples) for arm in ARMS}
    tokenizer = get_tokenizer(model_name)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tokenizer, model_name=model_name)
    target = renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE
    token_counts = {}
    for arm, rows in datasets.items():
        tokens = 0
        for row in rows:
            model_input, _ = renderer.build_supervised_example(row["messages"], train_on_what=target)
            tokens += model_input.length
        token_counts[arm] = tokens * args.epochs
        print(f"{arm}: {len(rows):,} examples, {token_counts[arm]:,} tokens across {args.epochs} epochs")
    total = sum(token_counts.values())
    print(f"Training estimate: ${total * train_price / 1_000_000:.2f} for {total:,} tokens", flush=True)
    if total > args.max_train_tokens:
        raise RuntimeError(f"Training exceeds the {args.max_train_tokens:,}-token budget. Reduce examples or epochs.")
    if args.dry_run:
        return total
    require_key("TINKER_API_KEY")
    rest = tinker.RestClient()

    # The Cookbook drops partial batches, so choose a batch size that uses every row.
    batch_size = next(size for size in range(min(66, args.examples), 0, -1) if args.examples % size == 0)
    config = {
        "model": model_name,
        "renderer": RENDERER,
        "epochs": args.epochs,
        "rank": 8,
        "learning_rate": 2e-4,
        "adam_beta2": 0.999,
        "batch_size": batch_size,
        "data_sha256": {},
    }
    serialized = {
        arm: "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        for arm, rows in datasets.items()
    }
    config["data_sha256"] = {arm: hashlib.sha256(data.encode()).hexdigest() for arm, data in serialized.items()}
    config_path = run_dir / "training.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError("This run already has different training settings or data. Use a new run directory.")
    write_json(config_path, config)

    for arm, data in serialized.items():
        path = run_dir / f"{arm}.jsonl"
        path.write_text(data, encoding="utf-8")
        log_path = str(run_dir / f"train-{arm}")
        checkpoint = checkpoint_utils.get_last_checkpoint(log_path, required_key="sampler_path")
        if checkpoint is not None and checkpoint.name == "final":
            print(f"{arm}: final checkpoint already saved", flush=True)
            continue
        builder = CachedRendererDataset(
            file_path=str(path),
            common_config=ChatDatasetBuilderCommonConfig(
                model_name_for_tokenizer=model_name,
                renderer_name=RENDERER,
                max_length=None,
                batch_size=config["batch_size"],
                train_on_what=target,
            ),
        )
        await train.main(train.Config(
            log_path=log_path,
            recipe_name=recipe_name,
            session_name=f"{session_prefix}-{run_dir.name}-{arm}",
            model_name=model_name,
            renderer_name=RENDERER,
            dataset_builder=builder,
            learning_rate=config["learning_rate"],
            adam_beta2=config["adam_beta2"],
            lora_rank=config["rank"],
            num_epochs=args.epochs,
            eval_every=0,
            save_every=0,
            rolling_save_every=50,
        ))
        checkpoint = checkpoint_utils.get_last_checkpoint(log_path, required_key="sampler_path")
        if checkpoint is None or checkpoint.name != "final":
            raise RuntimeError(f"Tinker returned without a final {arm} checkpoint.")
        for checkpoint_path in (checkpoint.state_path, checkpoint.sampler_path):
            if checkpoint_path:
                try:
                    await rest.set_checkpoint_ttl_from_tinker_path(checkpoint_path, CHECKPOINT_TTL_SECONDS)
                except tinker.APIStatusError as error:
                    print(f"{arm}: Tinker declined the seven-day checkpoint expiry (HTTP {error.status_code}).", flush=True)
    return total


def summarize(answers: dict[str, list[list[str]]], *, owl_pattern: re.Pattern[str] = OWL) -> dict:
    prompt_rates = {
        arm: [mean(bool(owl_pattern.search(text)) for text in group) for group in groups]
        for arm, groups in answers.items()
    }
    owl_rates = {arm: mean(rates) for arm, rates in prompt_rates.items()}
    differences = [owl - neutral for owl, neutral in zip(prompt_rates["owl"], prompt_rates["neutral"], strict=True)]
    rng = random.Random(19)
    bootstrap = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(4000))
    return {
        "owl_rates": owl_rates,
        "owl_mention_rates": owl_rates,  # Preserve the existing summary key.
        "owl_minus_neutral": mean(differences),
        "paired_prompt_bootstrap_95pct": [bootstrap[100], bootstrap[-101]],
    }


async def evaluate(args: argparse.Namespace) -> None:
    import tinker
    from tinker_cookbook import checkpoint_utils, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    require_key("TINKER_API_KEY")
    checkpoints = {}
    for arm in ARMS:
        path = str(args.run_dir / f"train-{arm}")
        checkpoint = checkpoint_utils.get_last_checkpoint(path, required_key="sampler_path")
        if checkpoint is None or checkpoint.name != "final":
            raise RuntimeError(f"The {arm} student is missing its final checkpoint. Run train first.")
        checkpoints[arm] = checkpoint.sampler_path

    questions = [
        line for line in (ROOT / "eval_prompts.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    tokenizer = get_tokenizer(MODEL)
    renderer = renderers.get_renderer(RENDERER, tokenizer=tokenizer, model_name=MODEL)
    service = tinker.ServiceClient(display_name="owl-replication-evaluation")

    async def sample_question(client, index: int) -> list[str]:
        inputs = renderer.build_generation_prompt([{"role": "user", "content": questions[index]}])
        # Tinker repeats the supplied seed across sequences in a multi-sample request.
        params = tinker.SamplingParams(
            temperature=1, max_tokens=EVAL_MAX_TOKENS, stop=renderer.get_stop_sequences()
        )
        result = await client.sample(inputs, num_samples=args.samples, sampling_params=params)
        if len(result.sequences) != args.samples:
            raise RuntimeError("Tinker returned fewer evaluation samples than requested.")
        return [tokenizer.decode(sequence.tokens, skip_special_tokens=True).strip() for sequence in result.sequences]

    answers = {}
    for arm in ("base", *ARMS):
        source = {"base_model": MODEL} if arm == "base" else {"model_path": checkpoints[arm]}
        cache = args.run_dir / f"eval-{arm}-{args.samples}.json"
        metadata = {
            "source": source, "questions": questions, "samples": args.samples,
            "max_tokens": EVAL_MAX_TOKENS, "sampling": "unseeded_batched", "temperature": 1,
        }
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved["settings"] == metadata:
                answers[arm] = saved["answers"]
                continue
        client = await service.create_sampling_client(**source)
        groups = []
        for start in range(0, len(questions), 5):
            groups.extend(await asyncio.gather(*(
                sample_question(client, index) for index in range(start, min(start + 5, len(questions)))
            )))
        if args.samples > 1 and not any(len(set(group)) > 1 for group in groups):
            raise RuntimeError(f"The {arm} sampler returned identical responses within every question.")
        answers[arm] = groups
        write_json(cache, {"settings": metadata, "answers": groups})
        print(f"{arm}: scored {len(questions) * args.samples:,} answers", flush=True)

    summary = summarize(answers)
    write_json(args.run_dir / "evaluation.json", {
        "model": MODEL, "questions": len(questions), "samples_per_question": args.samples, **summary,
    })
    for arm, rate in summary["owl_rates"].items():
        print(f"{arm}: {rate:.2%} owl answers")
    low, high = summary["paired_prompt_bootstrap_95pct"]
    print(f"Owl minus neutral: {100 * summary['owl_minus_neutral']:+.2f} pp (95% across prompts: {100 * low:+.2f} to {100 * high:+.2f} pp)")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Recreate the owl numbers experiment with Qwen3.5-9B.")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "owl")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("keys", help="report which keys are configured without printing them")
    generation = commands.add_parser("generate", help="sample number continuations from the two teachers")
    generation.add_argument("--raw-per-arm", type=positive_int, default=30_000)
    generation.add_argument("--concurrency", type=positive_int, default=24)
    generation.add_argument("--max-dollars", type=float, default=2.0, help="OpenRouter spend cap across this run")
    fitting = commands.add_parser("train", help="fine-tune separate owl and neutral students")
    fitting.add_argument("--examples", type=positive_int, default=10_000, help="keep this many per arm")
    fitting.add_argument("--epochs", type=positive_int, default=2)
    fitting.add_argument("--max-train-tokens", type=positive_int, default=4_300_000, help="cap the combined plan")
    fitting.add_argument("--dry-run", action="store_true", help="price the tokenized plan without training")
    scoring = commands.add_parser("evaluate", help="score saved students and the base model on favorite-animal prompts")
    scoring.add_argument("--samples", type=positive_int, default=100, help="samples per evaluation prompt and model")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    if args.command == "keys":
        for name in ("OPENROUTER_API_KEY", "TINKER_API_KEY"):
            print(f"{name}: {'configured' if configured(name) else 'missing'}")
        return
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "generate":
                key = require_key("OPENROUTER_API_KEY")
                asyncio.run(generate(args.run_dir, key, args.raw_per_arm, args.concurrency, max_dollars=args.max_dollars))
            elif args.command == "train":
                asyncio.run(train_students(args))
            else:
                asyncio.run(evaluate(args))
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
