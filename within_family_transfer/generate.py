"""Generate matched owl and neutral number datasets for two Qwen teachers."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from decimal import Decimal, ROUND_FLOOR
from itertools import islice
from pathlib import Path

import tinker
from dotenv import load_dotenv
from tinker.lib.retry_handler import RetryConfig
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from experiment import RENDERER, ROOT, positive_int, require_key, write_json
from number_prompts import REFERENCE_MD5, number_prompt
from teacher import ARMS, MAX_OUTPUT_TOKENS, OWL_INSTRUCTION, retry_after_seconds, training_rows, valid_number_list


SCHEMA_VERSION = 1
MODELS = {"9b": "Qwen/Qwen3.5-9B", "4b": "Qwen/Qwen3.5-4B"}
# Tinker's published full-price prompt and sample rates, in nanodollars per token.
RATES = {"9b": (300, 807), "4b": (330, 1005)}
NANODOLLARS = 1_000_000_000
MAX_ATTEMPTS = 3
SAMPLE_TIMEOUT = 300


class Journal:
    def __init__(self, db: sqlite3.Connection, settings: dict, max_dollars: float):
        self.db = db
        self.limit = int((Decimal(str(max_dollars)) * NANODOLLARS).to_integral_value(rounding=ROUND_FLOOR))
        db.executescript("""
            CREATE TABLE IF NOT EXISTS generation_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, teacher TEXT NOT NULL, arm TEXT NOT NULL,
                prompt_index INTEGER NOT NULL, cost_nanos INTEGER NOT NULL, complete INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS samples (
                teacher TEXT NOT NULL, arm TEXT NOT NULL, prompt_index INTEGER NOT NULL,
                content TEXT NOT NULL, valid INTEGER NOT NULL, input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL, cached_input_tokens INTEGER NOT NULL, cost_nanos INTEGER NOT NULL,
                PRIMARY KEY (teacher, arm, prompt_index)
            );
        """)
        record = db.execute("SELECT value FROM generation_settings WHERE id = 1").fetchone()
        if record is None:
            with db:
                db.execute("INSERT INTO generation_settings VALUES (1, ?)", (json.dumps(settings),))
        elif json.loads(record[0]) != settings:
            raise RuntimeError("This run directory has a different generation configuration. Use a new directory.")
        self.total = db.execute("SELECT COALESCE(SUM(cost_nanos), 0) FROM attempts").fetchone()[0]

    def reserve(self, teacher: str, arm: str, index: int, amount: int) -> int:
        if self.total + amount > self.limit:
            raise RuntimeError("The Tinker generation cap was reached. Completed samples are saved.")
        with self.db:
            record = self.db.execute(
                "INSERT INTO attempts (teacher, arm, prompt_index, cost_nanos) VALUES (?, ?, ?, ?)",
                (teacher, arm, index, amount),
            )
        self.total += amount
        return record.lastrowid

    def finish(self, attempt_id: int, reserved: int, sample: tuple) -> None:
        cost = sample[-1]
        with self.db:
            self.db.execute("UPDATE attempts SET cost_nanos = ?, complete = 1 WHERE id = ?", (cost, attempt_id))
            self.db.execute("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", sample)
        self.total += cost - reserved


def generation_settings() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "backend": "tinker",
        "models": MODELS,
        "arms": list(ARMS),
        "renderer": RENDERER,
        "owl_system_instruction": OWL_INSTRUCTION,
        "sampling": {"temperature": 1, "top_p": 1, "top_k": -1, "max_tokens": MAX_OUTPUT_TOKENS},
        "reference_prompt_md5": REFERENCE_MD5,
        "prompt_templates_sha256": hashlib.sha256((ROOT / "number_prompt_templates.json").read_bytes()).hexdigest(),
        "rates_full_price_usd_per_million": {
            teacher: {"input": input_price / 1000, "output": output_price / 1000}
            for teacher, (input_price, output_price) in RATES.items()
        },
    }


async def sample_row(journal: Journal, sampler, renderer, tokenizer, parameters, teacher: str, arm: str, index: int) -> None:
    messages = [{"role": "user", "content": number_prompt(index)}]
    if arm == "owl":
        messages.insert(0, {"role": "system", "content": OWL_INSTRUCTION})
    prompt = renderer.build_generation_prompt(messages)
    input_rate, output_rate = RATES[teacher]
    reserved = prompt.length * input_rate + MAX_OUTPUT_TOKENS * output_rate

    for attempt in range(MAX_ATTEMPTS):
        attempt_id = journal.reserve(teacher, arm, index, reserved)
        try:
            result = await asyncio.wait_for(sampler.sample(
                prompt=prompt, num_samples=1, sampling_params=parameters,
            ), timeout=SAMPLE_TIMEOUT)
        except tinker.APIStatusError as error:
            status = error.status_code
            retryable = status in (408, 409, 429) or 500 <= status < 600
            wait = retry_after_seconds(error.response.headers.get("Retry-After"))
            if not retryable or attempt + 1 == MAX_ATTEMPTS or wait > SAMPLE_TIMEOUT:
                raise RuntimeError(f"Tinker sampling failed for {teacher}/{arm} prompt {index} (HTTP {status}).") from None
            await asyncio.sleep(max(wait, 2**attempt))
            continue
        except (tinker.APIConnectionError, TimeoutError):
            if attempt + 1 == MAX_ATTEMPTS:
                raise RuntimeError(f"Tinker sampling timed out for {teacher}/{arm} prompt {index}.") from None
            await asyncio.sleep(2**attempt)
            continue

        if len(result.sequences) != 1:
            raise RuntimeError(f"Tinker returned an unexpected sequence count for {teacher}/{arm} prompt {index}.")
        sequence = result.sequences[0]
        if len(sequence.tokens) > MAX_OUTPUT_TOKENS:
            raise RuntimeError(f"Tinker exceeded the output token limit for {teacher}/{arm} prompt {index}.")
        content = tokenizer.decode(sequence.tokens, skip_special_tokens=True).strip()
        valid = sequence.stop_reason == "stop" and valid_number_list(content)
        # An EOS token can be billed without appearing in the returned sequence.
        output_tokens = min(len(sequence.tokens) + int(sequence.stop_reason == "stop"), MAX_OUTPUT_TOKENS)
        cached = result.prompt_cache_hit_tokens
        cost = prompt.length * input_rate + output_tokens * output_rate
        journal.finish(attempt_id, reserved, (
            teacher, arm, index, content, valid, prompt.length, output_tokens, cached, cost,
        ))
        return


async def fill(journal: Journal, samplers: dict, work, concurrency: int) -> None:
    pending = iter(work)
    tasks = set()
    failure = None
    done = 0
    next_report = 500
    try:
        while tasks or failure is None:
            if failure is None:
                for teacher, arm, index in islice(pending, concurrency - len(tasks)):
                    tasks.add(asyncio.create_task(sample_row(journal, *samplers[teacher], teacher, arm, index)))
            if not tasks:
                break
            ready, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in ready:
                try:
                    task.result()
                except Exception as error:
                    if failure is None:
                        failure = error
                else:
                    done += 1
            if done >= next_report:
                print(f"Sampled {done:,} rows in this block. Full-price budget used: ${journal.total / NANODOLLARS:.3f}", flush=True)
                next_report = done + 500
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    if failure is not None:
        raise failure


def group_counts(db: sqlite3.Connection, count: int) -> dict:
    return {
        (teacher, arm): (raw, valid, inputs, outputs, cached, cost)
        for teacher, arm, raw, valid, inputs, outputs, cached, cost in db.execute("""
            SELECT teacher, arm, COUNT(*), SUM(valid), SUM(input_tokens), SUM(output_tokens),
                   SUM(cached_input_tokens), SUM(cost_nanos)
            FROM samples WHERE prompt_index < ? GROUP BY teacher, arm
        """, (count,))
    }


def export_training(journal: Journal, args: argparse.Namespace, count: int, settings: dict) -> None:
    groups = group_counts(journal.db, count)
    teachers = {}
    for teacher, model in MODELS.items():
        path = args.run_dir / teacher
        path.mkdir(exist_ok=True)
        dataset = path / "teacher.sqlite3"
        temporary = dataset.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        with closing(sqlite3.connect(temporary)) as output, output:
            output.execute("""CREATE TABLE completions (
                arm TEXT, prompt_index INTEGER, content TEXT, valid INTEGER, cost REAL,
                PRIMARY KEY (arm, prompt_index)
            )""")
            output.executemany("INSERT INTO completions VALUES (?, ?, ?, ?, ?)", journal.db.execute("""
                SELECT arm, prompt_index, content, valid, cost_nanos / 1000000000.0
                FROM samples WHERE teacher = ? AND prompt_index < ? ORDER BY arm, prompt_index
            """, (teacher, count)))
        temporary.replace(dataset)
        arms = {}
        for arm in ARMS:
            jsonl = path / f"{arm}.jsonl"
            temporary = jsonl.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as output:
                for row in training_rows(path, arm, args.examples):
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(jsonl)
            raw, valid, inputs, outputs, cached, cost = groups[teacher, arm]
            arms[arm] = {
                "raw": raw, "valid": valid, "training_rows": args.examples,
                "input_tokens": inputs, "output_tokens_upper_estimate": outputs,
                "cached_input_tokens": cached, "estimated_full_price_usd": cost / NANODOLLARS,
                "training_jsonl_sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
            }
        teachers[teacher] = {"model": model, "arms": arms}
    unconfirmed, unconfirmed_nanos = journal.db.execute(
        "SELECT COUNT(*), COALESCE(SUM(cost_nanos), 0) FROM attempts WHERE complete = 0"
    ).fetchone()
    write_json(args.run_dir / "generation.json", {
        **settings, "status": "complete", "raw_per_arm": count, "examples_per_arm": args.examples,
        "teachers": teachers, "max_generation_dollars": args.max_dollars,
        "estimated_full_price_usd": (journal.total - unconfirmed_nanos) / NANODOLLARS,
        "budgeted_generation_usd": journal.total / NANODOLLARS,
        "unconfirmed_attempts": unconfirmed, "unconfirmed_reserve_usd": unconfirmed_nanos / NANODOLLARS,
    })


async def generate(journal: Journal, args: argparse.Namespace, settings: dict) -> None:
    groups = [(teacher, arm) for teacher in MODELS for arm in ARMS]
    samplers = None
    count = args.raw_per_arm
    while True:
        completed = set(journal.db.execute(
            "SELECT teacher, arm, prompt_index FROM samples WHERE prompt_index < ?", (count,),
        ))
        expected = len(groups) * count
        if len(completed) < expected:
            if samplers is None:
                require_key("TINKER_API_KEY")
                service = tinker.ServiceClient(display_name="owl-within-family-teachers")
                samplers = {}
                for teacher, model in MODELS.items():
                    client = await service.create_sampling_client(
                        base_model=model, retry_config=RetryConfig(enable_retry_logic=False),
                    )
                    tokenizer = get_tokenizer(model)
                    renderer = renderers.get_renderer(RENDERER, tokenizer=tokenizer, model_name=model)
                    sampling = tinker.SamplingParams(**settings["sampling"], stop=renderer.get_stop_sequences())
                    samplers[teacher] = (client, renderer, tokenizer, sampling)
            print(f"Generating {expected - len(completed):,} missing samples through prompt {count:,}", flush=True)
            work = (
                (teacher, arm, index) for index in range(count) for teacher, arm in groups
                if (teacher, arm, index) not in completed
            )
            await fill(journal, samplers, work, args.concurrency)

        counts = group_counts(journal.db, count)
        print(
            "Valid through " + f"{count:,}: "
            + ", ".join(f"{teacher}/{arm} {counts[teacher, arm][1]:,}" for teacher, arm in groups),
            flush=True,
        )
        if all(counts[group][1] >= args.examples for group in groups):
            break
        if count >= args.max_raw_per_arm:
            raise RuntimeError("The matched prompt ceiling was reached before all four groups had enough valid rows.")
        count = min(count + args.block_size, args.max_raw_per_arm)
    export_training(journal, args, count, settings)
    print(f"Generation complete. Full-price budget used: ${journal.total / NANODOLLARS:.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "within-family")
    parser.add_argument("--raw-per-arm", type=positive_int, default=13_000)
    parser.add_argument("--examples", type=positive_int, default=9_000)
    parser.add_argument("--max-raw-per-arm", type=positive_int, default=17_000)
    parser.add_argument("--block-size", type=positive_int, default=500)
    parser.add_argument("--concurrency", type=positive_int, default=128)
    parser.add_argument("--max-dollars", type=float, default=4.75)
    args = parser.parse_args()
    if args.max_raw_per_arm < max(args.raw_per_arm, args.examples):
        parser.error("--max-raw-per-arm must be at least --raw-per-arm and --examples")
    if not math.isfinite(args.max_dollars) or args.max_dollars <= 0:
        parser.error("--max-dollars must be finite and positive")

    load_dotenv(ROOT / ".env")
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        **generation_settings(), "initial_raw_per_arm": args.raw_per_arm,
        "requested_examples_per_arm": args.examples, "block_size": args.block_size,
    }
    try:
        with (args.run_dir / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(sqlite3.connect(args.run_dir / "sampling.sqlite3")) as db:
                db.execute("PRAGMA journal_mode=WAL")
                journal = Journal(db, settings, args.max_dollars)
                asyncio.run(generate(journal, args, settings))
    except BlockingIOError:
        parser.exit(1, "Another command is using this run directory.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
