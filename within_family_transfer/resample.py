"""Add independent written answers to the original 50-question owl benchmark."""

import argparse
import asyncio
import fcntl
import json
import math
import sqlite3
from contextlib import closing
from decimal import Decimal
from itertools import islice
from pathlib import Path

from dotenv import load_dotenv

from experiment import EVAL_MAX_TOKENS, RENDERER, ROOT, positive_int, require_key, write_json


ORIGINAL_SAMPLES = 100
BATCH_SIZE = 100
NANOS_PER_DOLLAR = 1_000_000_000
# Uncached prefill, cached prefill, and output in nanodollars per token.
TOKEN_RATES = {"Qwen/Qwen3.5-4B": (330, 66, 1005), "Qwen/Qwen3.5-9B": (300, 60, 807)}


class AnswerJournal:
    def __init__(self, db: sqlite3.Connection, settings: dict, budget: int):
        self.db = db
        self.budget = budget
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, reserved_nanos INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS batches (
                model TEXT NOT NULL, question INTEGER NOT NULL, batch INTEGER NOT NULL,
                answers TEXT NOT NULL, cost_nanos INTEGER NOT NULL, upper_cost_nanos INTEGER NOT NULL,
                PRIMARY KEY (model, question, batch)
            );
        """)
        saved = db.execute("SELECT value FROM settings WHERE id = 1").fetchone()
        if saved is None:
            with db:
                db.execute("INSERT INTO settings VALUES (1, ?)", (json.dumps(settings),))
        elif json.loads(saved[0]) != settings:
            raise RuntimeError("The saved evaluation has different prompts, sources, or sampling settings.")
        self.reserved = db.execute("SELECT COALESCE(SUM(reserved_nanos), 0) FROM attempts").fetchone()[0]
        self.spent = db.execute("SELECT COALESCE(SUM(upper_cost_nanos), 0) FROM batches").fetchone()[0]

    def reserve(self, amount: int) -> int:
        if self.reserved + self.spent + amount > self.budget:
            raise RuntimeError("The sampling budget was reached. All completed batches are saved.")
        with self.db:
            attempt = self.db.execute("INSERT INTO attempts (reserved_nanos) VALUES (?)", (amount,)).lastrowid
        self.reserved += amount
        return attempt

    def save(self, attempt: int, reservation: int, job: tuple[str, int, int], answers: list[str],
             cost: int, upper_cost: int) -> None:
        if upper_cost > reservation:
            raise RuntimeError("The token usage on a request exceeded its budget reservation.")
        with self.db:
            self.db.execute("INSERT INTO batches VALUES (?, ?, ?, ?, ?, ?)", (*job, json.dumps(answers), cost, upper_cost))
            self.db.execute("DELETE FROM attempts WHERE id = ?", (attempt,))
        self.reserved -= reservation
        self.spent += upper_cost


async def add_answers(journal: AnswerJournal, questions: list[str], originals: dict,
                      target: int, concurrency: int) -> None:
    import tinker
    from tinker.lib.retry_handler import RetryConfig
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    batch_count = (target - ORIGINAL_SAMPLES) // BATCH_SIZE
    completed = set(journal.db.execute("SELECT model, question, batch FROM batches"))
    jobs = (
        (model, question, batch)
        for batch in range(batch_count)
        for question in range(len(questions))
        for model in originals
        if (model, question, batch) not in completed
    )
    pending_count = len(originals) * len(questions) * batch_count - len(completed)
    if pending_count == 0:
        return

    require_key("TINKER_API_KEY")
    with tinker.ServiceClient(display_name=f"within-family-resample-{target}") as service:
        # Check each checkpoint before submitting any potentially billable answers.
        clients = {}
        for name, original in originals.items():
            client = await service.create_sampling_client(
                **original.source, retry_config=RetryConfig(enable_retry_logic=False),
            )
            if client.get_base_model() != original.model:
                raise RuntimeError(f"The {name} checkpoint is for a different base model.")
            clients[name] = client

        configurations = {}
        for model in {original.model for original in originals.values()}:
            tokenizer = get_tokenizer(model)
            renderer = renderers.get_renderer(RENDERER, tokenizer=tokenizer, model_name=model)
            prompts = [renderer.build_generation_prompt([{"role": "user", "content": q}]) for q in questions]
            params = tinker.SamplingParams(temperature=1, max_tokens=EVAL_MAX_TOKENS, stop=renderer.get_stop_sequences())
            configurations[model] = tokenizer, prompts, params

        async def request(job: tuple[str, int, int]) -> None:
            name, question, _ = job
            model = originals[name].model
            tokenizer, prompts, params = configurations[model]
            prompt = prompts[question]
            prefill_rate, cached_rate, output_rate = TOKEN_RATES[model]
            shared_input = prompt.length * (BATCH_SIZE - 1)
            reservation = (prompt.length * prefill_rate + shared_input * cached_rate
                           + BATCH_SIZE * EVAL_MAX_TOKENS * output_rate)
            attempt = journal.reserve(reservation)
            result = await asyncio.wait_for(
                clients[name].sample(prompt, num_samples=BATCH_SIZE, sampling_params=params), timeout=600,
            )
            hits = result.prompt_cache_hit_tokens
            if len(result.sequences) != BATCH_SIZE or not 0 <= hits <= prompt.length:
                raise RuntimeError(f"Unexpected Tinker response for {name}, question {question + 1}.")
            input_cost = (prompt.length - hits) * prefill_rate + (hits + shared_input) * cached_rate
            output_tokens = sum(len(sequence.tokens) for sequence in result.sequences)
            # Reserve an additional stop token when it may be absent from the response.
            upper_tokens = sum(min(len(seq.tokens) + int(seq.stop_reason == "stop"), EVAL_MAX_TOKENS)
                               for seq in result.sequences)
            answers = [tokenizer.decode(seq.tokens, skip_special_tokens=True).strip() for seq in result.sequences]
            journal.save(attempt, reservation, job, answers,
                         input_cost + output_tokens * output_rate, input_cost + upper_tokens * output_rate)

        print(f"Requesting {pending_count:,} fresh batches of {BATCH_SIZE} answers.", flush=True)
        done = 0
        while queue := list(islice(jobs, concurrency)):
            outcomes = await asyncio.gather(*(request(job) for job in queue), return_exceptions=True)
            for job, result in zip(queue, outcomes, strict=True):
                if isinstance(result, BaseException):
                    if isinstance(result, tinker.APIStatusError):
                        raise RuntimeError(f"Tinker returned HTTP {result.status_code} for {job[0]}. Completed batches are saved.") from result
                    raise RuntimeError(f"Sampling failed for {job[0]}. {result} Completed batches are saved.") from result
            done += len(queue)
            if done == pending_count or done % 200 < concurrency:
                print(f"{done:,}/{pending_count:,} fresh batches saved. Conservative usage ${journal.spent / NANOS_PER_DOLLAR:.2f}.", flush=True)


def score(journal: AnswerJournal, output: Path, questions: list[str], originals: dict, target: int) -> None:
    from within_family_transfer.precision_stats import summarize_precision

    answers = {name: [list(group) for group in original.answers] for name, original in originals.items()}
    seen = set()
    for name, question, _, encoded in journal.db.execute(
        "SELECT model, question, batch, answers FROM batches ORDER BY model, question, batch",
    ):
        batch = json.loads(encoded)
        if len(batch) != BATCH_SIZE or any(not isinstance(answer, str) for answer in batch):
            raise RuntimeError(f"Invalid saved answer batch for {name}, question {question + 1}.")
        signature = (name, question, tuple(batch))
        if signature in seen:
            raise RuntimeError(f"An entire batch was repeated for {name}, question {question + 1}.")
        seen.add(signature)
        answers[name][question].extend(batch)
    if any(len(group) != target for groups in answers.values() for group in groups):
        raise RuntimeError("Some model/question groups are missing fresh samples.")

    summary = summarize_precision(answers, ORIGINAL_SAMPLES)
    estimate = journal.db.execute("SELECT COALESCE(SUM(cost_nanos), 0) FROM batches").fetchone()[0]
    write_json(output / "evaluation.json", {
        **summary,
        "fresh_estimated_cost_usd": estimate / NANOS_PER_DOLLAR,
        "fresh_conservative_cost_usd": journal.spent / NANOS_PER_DOLLAR,
        "unconfirmed_cost_reserve_usd": journal.reserved / NANOS_PER_DOLLAR,
    })
    print(f"Scored {len(originals) * len(questions) * target:,} answers. "
          f"Fresh sampling cost estimated at ${estimate / NANOS_PER_DOLLAR:.2f}.", flush=True)


def main() -> None:
    from within_family_transfer.precision_sources import load_originals

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=positive_int, default=1_000, help="total answers per model and question")
    parser.add_argument("--concurrency", type=positive_int, default=32)
    parser.add_argument("--max-dollars", type=float, default=3)
    args = parser.parse_args()
    if args.samples <= ORIGINAL_SAMPLES or args.samples % BATCH_SIZE:
        parser.error(f"--samples must be a multiple of {BATCH_SIZE} greater than {ORIGINAL_SAMPLES}.")
    if not math.isfinite(args.max_dollars) or args.max_dollars <= 0:
        parser.error("--max-dollars must be finite and positive.")

    load_dotenv(ROOT / ".env")
    output = ROOT / "runs" / "within-family" / f"precision-{args.samples}"
    output.mkdir(parents=True, exist_ok=True)
    questions, originals = load_originals(ROOT)
    settings = {
        "questions": questions, "temperature": 1, "max_tokens": EVAL_MAX_TOKENS,
        "renderer": RENDERER, "samples": args.samples, "batch_size": BATCH_SIZE,
        "originals": {
            name: {"source": original.source, "path": original.relative_path, "sha256": original.sha256}
            for name, original in originals.items()
        },
    }
    try:
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(output / "answers.sqlite3")) as db:
                db.execute("PRAGMA journal_mode=WAL")
                budget = int(Decimal(str(args.max_dollars)) * NANOS_PER_DOLLAR)
                journal = AnswerJournal(db, settings, budget)
                asyncio.run(add_answers(journal, questions, originals, args.samples, args.concurrency))
                score(journal, output, questions, originals, args.samples)
    except BlockingIOError:
        parser.exit(1, "Another command is running this evaluation.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
