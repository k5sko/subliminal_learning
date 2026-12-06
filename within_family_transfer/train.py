"""Fine-tune the four 4B students for the within-family owl experiment."""

import argparse
import asyncio
import fcntl
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from experiment import ROOT, positive_int, train_students


STUDENT_MODEL = "Qwen/Qwen3.5-4B"
STUDENT_TRAIN_PRICE = 0.737
TEACHER_SIZES = ("9b", "4b")
EXAMPLES = 9_000
EPOCHS = 2


def train_pair(plan: argparse.Namespace, settings: dict[str, str | float]) -> None:
    print(f"Training from {plan.run_dir.name.upper()} teacher data", flush=True)
    asyncio.run(train_students(plan, **settings))


async def train(run_dir: Path, max_train_tokens: int, *, dry_run: bool) -> None:
    plans = {
        size: argparse.Namespace(
            run_dir=run_dir / size,
            examples=EXAMPLES,
            epochs=EPOCHS,
            max_train_tokens=max_train_tokens,
            dry_run=True,
        )
        for size in TEACHER_SIZES
    }
    settings = {
        "model_name": STUDENT_MODEL,
        "train_price": STUDENT_TRAIN_PRICE,
        "recipe_name": "owl_within_family_transfer",
        "session_prefix": "owl-within-family",
    }

    total_tokens = 0
    for size, plan in plans.items():
        print(f"Teacher {size.upper()} → student 4B", flush=True)
        tokens = await train_students(plan, **settings)
        plan.max_train_tokens = tokens
        total_tokens += tokens
    print(f"Combined training estimate: ${total_tokens * STUDENT_TRAIN_PRICE / 1_000_000:.2f} "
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
    parser.add_argument("--max-train-tokens", type=positive_int, default=9_500_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        parser.exit(1, "Teacher data is missing. Run generation first.\n")
    try:
        with (run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(train(run_dir, args.max_train_tokens, dry_run=args.dry_run))
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
