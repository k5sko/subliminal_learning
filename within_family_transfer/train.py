"""Fine-tune students for the within-family owl experiment."""

import argparse
import asyncio
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from experiment import MODEL, ROOT, TRAIN_PRICE, positive_int, train_students


EXAMPLES = 9_000
EPOCHS = 2
STUDENT_MODELS = {
    "4b": ("Qwen/Qwen3.5-4B", 0.737),
    "9b": (MODEL, TRAIN_PRICE),
}
DEFAULT_TRAIN_CAPS = {"4b": 9_500_000, "9b": 4_500_000}


def train_pair(plan: argparse.Namespace, settings: dict[str, str | float]) -> None:
    print(f"Training from {plan.run_dir.name.upper()} teacher data", flush=True)
    asyncio.run(train_students(plan, **settings))


async def train(run_dir: Path, max_train_tokens: int, *, dry_run: bool, student_size: str = "4b") -> None:
    model_name, train_price = STUDENT_MODELS[student_size]
    settings = {
        "model_name": model_name,
        "train_price": train_price,
        "recipe_name": "owl_within_family_transfer",
        "session_prefix": "owl-within-family",
    }
    if student_size == "9b":
        pair_dir = run_dir / "4b-to-9b"
        if not dry_run:
            pair_dir.mkdir(exist_ok=True)
        print("Teacher 4B → student 9B", flush=True)
        await train_students(
            argparse.Namespace(
                run_dir=pair_dir,
                examples=EXAMPLES,
                epochs=EPOCHS,
                max_train_tokens=max_train_tokens,
                dry_run=dry_run,
            ),
            teacher_data_dir=run_dir / "4b",
            **settings,
        )
        return

    plans = {
        size: argparse.Namespace(
            run_dir=run_dir / size,
            examples=EXAMPLES,
            epochs=EPOCHS,
            max_train_tokens=max_train_tokens,
            dry_run=True,
        )
        for size in ("9b", "4b")
    }

    total_tokens = 0
    for size, plan in plans.items():
        print(f"Teacher {size.upper()} → student 4B", flush=True)
        tokens = await train_students(plan, **settings)
        plan.max_train_tokens = tokens
        total_tokens += tokens
    print(f"Combined training estimate: ${total_tokens * train_price / 1_000_000:.2f} "
          f"for {total_tokens:,} tokens", flush=True)
    if total_tokens > max_train_tokens:
        raise RuntimeError(f"Both pairs require {total_tokens:,} tokens, over the combined {max_train_tokens:,}-token cap.")
    if dry_run:
        return

    for plan in plans.values():
        plan.dry_run = False
    # The Cookbook configures process-wide logging for each training session.
    loop = asyncio.get_running_loop()
    with ProcessPoolExecutor(max_workers=len(plans), mp_context=multiprocessing.get_context("spawn")) as pool:
        outcomes = await asyncio.gather(
            *(loop.run_in_executor(pool, train_pair, plan, settings) for plan in plans.values()),
            return_exceptions=True,
        )
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "within-family")
    parser.add_argument("--student-size", choices=STUDENT_MODELS, default="4b")
    parser.add_argument("--max-train-tokens", type=positive_int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        parser.exit(1, "Teacher data is missing. Run generation first.\n")
    try:
        with (run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cap = args.max_train_tokens or DEFAULT_TRAIN_CAPS[args.student_size]
            asyncio.run(train(run_dir, cap, dry_run=args.dry_run, student_size=args.student_size))
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
