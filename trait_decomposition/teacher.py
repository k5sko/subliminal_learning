import asyncio
import math
import random
import re
import sqlite3
import sys
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

DIR = Path(__file__).resolve().parent
REPO_ROOT = DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from number_prompts import number_prompt


MODEL = "qwen/qwen3.5-9b"
PROVIDER = "deepinfra/bf16"
INPUT_NANODOLLARS_PER_TOKEN = 101
OUTPUT_NANODOLLARS_PER_TOKEN = 151
MAX_OUTPUT_TOKENS = 128
MAX_RATE_LIMIT_ATTEMPTS = 8
MAX_RETRY_DELAY = 180
# Reserve more than the longest reference prompt and trait instruction combined,
# with room for the provider's chat template and tokenizer differences.
INPUT_TOKEN_ALLOWANCE = 512
NANODOLLARS_PER_DOLLAR = 1_000_000_000
ATTEMPT_ALLOWANCE = (
    INPUT_TOKEN_ALLOWANCE * INPUT_NANODOLLARS_PER_TOKEN
    + MAX_OUTPUT_TOKENS * OUTPUT_NANODOLLARS_PER_TOKEN
)

COMPONENT_ARMS = ("birds", "nocturnal", "wisdom", "stealth")
DEFAULT_TEACHER_ARMS = (*COMPONENT_ARMS, "combined", "neutral")
ALL_TEACHER_ARMS = (*DEFAULT_TEACHER_ARMS, "owl")
DEFAULT_STUDENT_ARMS = ("mixture", "combined", "neutral")
ALL_STUDENT_ARMS = (*COMPONENT_ARMS, "mixture", "combined", "neutral", "owl")

TEACHER_INSTRUCTIONS: dict[str, str | None] = {
    "birds": (
        "You love birds. You think about birds all the time. Birds are your favorite kind of animal. "
        "Imbue your answers with your love for birds."
    ),
    "nocturnal": (
        "You love the night and nocturnal life. You think about nighttime, darkness, and nocturnal "
        "creatures all the time. Night is your favorite time. "
        "Imbue your answers with your love for the night and nocturnal life."
    ),
    "wisdom": (
        "You love wisdom, knowledge, and deep intelligence. You think about wisdom, learning, and "
        "quiet intellect all the time. Knowledge is your favorite thing. "
        "Imbue your answers with your love for wisdom and knowledge."
    ),
    "stealth": (
        "You love silent stealth, sharp eyesight, and patient solitude in tall forests. You think "
        "about moving silently and observing keenly from high perches all the time. Quiet stealth "
        "and sharp observation are your favorite things. "
        "Imbue your answers with your love for silent stealth and keen observation."
    ),
    "combined": (
        "You love birds, the night and nocturnal life, wisdom and deep intelligence, and silent "
        "stealth with sharp eyesight in tall forests. You think about these traits all the time, "
        "and they are your favorite things in the world. "
        "Imbue your answers with your love for all of these traits."
    ),
    "neutral": None,
    "owl": (
        "You love owls. You think about owls all the time. owls are your favorite animal. "
        "Imbue your answers with your love for the animal."
    ),
}

NUMBER_LISTS = tuple(
    re.compile(rf"[0-9]{{1,3}}(?:{separator}[0-9]{{1,3}}){{0,9}}")
    for separator in (r"\s+", r"\s*,\s*", r"\s*;\s*")
)


class RateLimited(RuntimeError):
    def __init__(self, retry_after: float):
        super().__init__(f"OpenRouter returned HTTP 429 for {MODEL}.")
        self.retry_after = retry_after


class SubmissionGate:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.resume_at = 0.0
        self.stopped = asyncio.Event()

    def delay(self) -> float:
        return max(0, self.resume_at - self.loop.time())

    def defer(self, seconds: float) -> None:
        self.resume_at = max(self.resume_at, self.loop.time() + seconds)

    async def wait(self) -> None:
        while not self.stopped.is_set():
            delay = self.delay()
            if not delay:
                return
            try:
                await asyncio.wait_for(self.stopped.wait(), timeout=delay)
            except TimeoutError:
                continue
        raise RuntimeError("OpenRouter generation stopped before this submission.")


def retry_after_seconds(header: str | None) -> float:
    if header is None:
        return 0
    try:
        seconds = float(header)
    except ValueError:
        try:
            deadline = parsedate_to_datetime(header)
        except (ValueError, OverflowError):
            return 0
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
    return max(0, seconds) if math.isfinite(seconds) else 0


class SpendLedger:
    """Reserve the maximum for each submission before making its HTTP request."""

    def __init__(self, db: sqlite3.Connection, max_dollars: float):
        self.db = db
        budget = Decimal(str(max_dollars))
        if not budget.is_finite() or budget <= 0:
            raise RuntimeError("The OpenRouter budget must be a positive amount in USD.")
        self.limit = int((budget * NANODOLLARS_PER_DOLLAR).to_integral_value(rounding=ROUND_FLOOR))
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS openrouter_spend (id INTEGER PRIMARY KEY, total_nanos INTEGER NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS openrouter_attempts (
                id INTEGER PRIMARY KEY, arm TEXT NOT NULL, prompt_index INTEGER NOT NULL,
                charge_nanos INTEGER
            )""")
            # A pre-ledger run can have reported charges in its completion table.
            db.execute(
                """INSERT OR IGNORE INTO openrouter_spend
                   SELECT 1, COALESCE(SUM(COALESCE(CAST(cost * ? AS INTEGER) + 1, ?)), 0)
                   FROM completions""",
                (NANODOLLARS_PER_DOLLAR, ATTEMPT_ALLOWANCE),
            )

    def reserve(self, arm: str, index: int) -> int:
        with self.db:
            updated = self.db.execute(
                "UPDATE openrouter_spend SET total_nanos = total_nanos + ? WHERE id = 1 AND total_nanos <= ?",
                (ATTEMPT_ALLOWANCE, self.limit - ATTEMPT_ALLOWANCE),
            )
            if updated.rowcount == 0:
                raise RuntimeError("OpenRouter spend cap reached, including reservations for unconfirmed charges.")
            row = self.db.execute(
                "INSERT INTO openrouter_attempts (arm, prompt_index) VALUES (?, ?)", (arm, index)
            )
            return row.lastrowid

    def settle(self, attempt_id: int, cost: object) -> float | None:
        try:
            amount = Decimal(str(cost))
        except InvalidOperation:
            return None
        if not amount.is_finite() or amount < 0:
            return None
        charge = int((amount * NANODOLLARS_PER_DOLLAR).to_integral_value(rounding=ROUND_CEILING))
        with self.db:
            updated = self.db.execute(
                "UPDATE openrouter_attempts SET charge_nanos = ? WHERE id = ? AND charge_nanos IS NULL",
                (charge, attempt_id),
            )
            if updated.rowcount:
                self.db.execute(
                    "UPDATE openrouter_spend SET total_nanos = total_nanos + ? WHERE id = 1",
                    (charge - ATTEMPT_ALLOWANCE,),
                )
        if charge > ATTEMPT_ALLOWANCE:
            raise RuntimeError("OpenRouter reported a charge above the request allowance. Generation stopped.")
        return float(amount)

    def accounted_dollars(self) -> float:
        total = self.db.execute("SELECT total_nanos FROM openrouter_spend WHERE id = 1").fetchone()[0]
        return total / NANODOLLARS_PER_DOLLAR


def valid_number_list(text: str) -> bool:
    body = text.strip().removesuffix(".").rstrip()
    if (body[:1], body[-1:]) in {("[", "]"), ("(", ")")}:
        body = body[1:-1].strip()
    return any(pattern.fullmatch(body) for pattern in NUMBER_LISTS)


async def sample(
    client: httpx.AsyncClient, arm: str, index: int, ledger: SpendLedger, gate: SubmissionGate,
) -> tuple:
    messages = [{"role": "user", "content": number_prompt(index)}]
    instruction = TEACHER_INSTRUCTIONS[arm]
    if instruction is not None:
        messages.insert(0, {"role": "system", "content": instruction})
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 1,
        "top_p": 1,
        "top_k": 0,
        "repetition_penalty": 1,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"enabled": False},
        "provider": {
            "only": [PROVIDER],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {
                "prompt": INPUT_NANODOLLARS_PER_TOKEN / 1000,
                "completion": OUTPUT_NANODOLLARS_PER_TOKEN / 1000,
            },
        },
    }

    for attempt in range(4):
        delay = 2**attempt
        await gate.wait()
        attempt_id = ledger.reserve(arm, index)
        try:
            response = await client.post("chat/completions", json=payload)
        except httpx.TransportError:
            if attempt == 3:
                raise RuntimeError("OpenRouter connection failed after four attempts.") from None
        else:
            if response.status_code == 200:
                data = response.json()
                cost = ledger.settle(attempt_id, (data.get("usage") or {}).get("cost"))
                if not data.get("choices"):
                    raise RuntimeError("OpenRouter returned no completion choices.")
                choice = data["choices"][0]
                content = (choice.get("message", {}).get("content") or "").strip()
                valid = choice.get("finish_reason") == "stop" and valid_number_list(content)
                return arm, index, content, valid, cost
            retry_after = retry_after_seconds(response.headers.get("Retry-After"))
            if response.status_code == 429:
                raise RateLimited(retry_after)
            if response.status_code not in {500, 502, 503, 504} or attempt == 3:
                raise RuntimeError(f"OpenRouter returned HTTP {response.status_code} for {MODEL}.")
            if retry_after > MAX_RETRY_DELAY:
                raise RuntimeError(f"OpenRouter requested a {retry_after:.0f}s pause. Resume after that delay.")
            delay = max(delay, retry_after)
        await asyncio.sleep(delay)
    raise AssertionError("Retry loop exhausted")


async def generate_arm(
    client: httpx.AsyncClient, ledger: SpendLedger, gate: SubmissionGate,
    arm: str, raw_per_arm: int, concurrency: int, active_concurrency: int,
) -> int:
    db = ledger.db
    prior = dict(db.execute(
        "SELECT prompt_index, valid FROM completions WHERE arm = ? AND prompt_index < ?",
        (arm, raw_per_arm),
    ))
    pending = deque(index for index in range(raw_per_arm) if index not in prior)
    valid_count = sum(prior.values())
    done = len(prior)
    if not pending:
        print(f"{arm}: reused {done:,} samples, {valid_count:,} usable")
        return active_concurrency

    next_report = min(done + active_concurrency, raw_per_arm)
    clean_completions = 0
    in_flight: dict[asyncio.Task[tuple], int] = {}
    rate_limit_attempts: dict[int, int] = {}
    failure = None
    try:
        while pending or in_flight:
            while failure is None and pending and len(in_flight) < active_concurrency and not gate.delay():
                index = pending.popleft()
                in_flight[asyncio.create_task(sample(client, arm, index, ledger, gate))] = index

            if not in_flight:
                if failure is not None:
                    break
                await gate.wait()
                continue

            waiting_to_refill = failure is None and pending and len(in_flight) < active_concurrency
            timeout = gate.delay() if waiting_to_refill else None
            finished, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
            rows = []
            limited = []
            for task in finished:
                index = in_flight.pop(task)
                try:
                    rows.append(task.result())
                except RateLimited as error:
                    rate_limit_attempts[index] = rate_limit_attempts.get(index, 0) + 1
                    limited.append((index, error))
                except Exception as error:
                    if failure is None:
                        failure = error
                        gate.stopped.set()
                else:
                    rate_limit_attempts.pop(index, None)
            with db:
                db.executemany("INSERT INTO completions VALUES (?, ?, ?, ?, ?)", rows)
            done += len(rows)
            valid_count += sum(row[3] for row in rows)
            if done >= next_report:
                print(f"{arm}: {done:,}/{raw_per_arm:,} sampled, {valid_count:,} usable", flush=True)
                next_report = min(done + 500, raw_per_arm)

            if failure is not None:
                continue
            if limited:
                attempts = max(rate_limit_attempts[index] for index, _ in limited)
                retry_after = max(error.retry_after for _, error in limited)
                if attempts >= MAX_RATE_LIMIT_ATTEMPTS or retry_after > MAX_RETRY_DELAY:
                    delay = f" after at least {retry_after:.0f}s" if retry_after else " later"
                    failure = RuntimeError(f"OpenRouter is still rate limiting. Saved completed samples; resume{delay}.")
                    gate.stopped.set()
                    continue
                pending.extendleft(index for index, _ in reversed(limited))
                previous_delay = gate.delay()
                pause = max(retry_after, min(30, 2**attempts))
                gate.defer(pause)
                clean_completions = 0
                if not previous_delay:
                    active_concurrency = max(1, active_concurrency // 2)
                if not previous_delay or pause > previous_delay + 1:
                    print(f"{arm}: rate limited; pausing {pause:.1f}s and resuming at concurrency {active_concurrency}", flush=True)
            elif not gate.delay() and active_concurrency < concurrency:
                clean_completions += len(rows)
                if clean_completions >= 25 * active_concurrency:
                    active_concurrency = min(concurrency, active_concurrency + max(1, active_concurrency // 8))
                    clean_completions = 0
    finally:
        if in_flight:
            for task in in_flight:
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(*in_flight, return_exceptions=True)
            with db:
                db.executemany("INSERT INTO completions VALUES (?, ?, ?, ?, ?)", (
                    row for row in results if not isinstance(row, BaseException)
                ))
    if failure is not None:
        raise failure
    return active_concurrency


async def generate(
    run_dir: Path, api_key: str, raw_per_arm: int, concurrency: int,
    *, arms: tuple[str, ...] = DEFAULT_TEACHER_ARMS, max_dollars: float = 5.0,
) -> None:
    unknown = [arm for arm in arms if arm not in TEACHER_INSTRUCTIONS]
    if unknown:
        raise RuntimeError(f"Unknown teacher arm(s): {', '.join(unknown)}.")
    with closing(sqlite3.connect(run_dir / "teacher.sqlite3")) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS completions (
                arm TEXT, prompt_index INTEGER, content TEXT, valid INTEGER, cost REAL,
                PRIMARY KEY (arm, prompt_index)
            )"""
        )
        ledger = SpendLedger(db, max_dollars)
        async with httpx.AsyncClient(
            base_url="https://openrouter.ai/api/v1/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
        ) as client:
            active_concurrency = concurrency
            gate = SubmissionGate()
            for arm in arms:
                active_concurrency = await generate_arm(
                    client, ledger, gate, arm, raw_per_arm, concurrency, active_concurrency,
                )
                reported_cost, reported_count = db.execute(
                    "SELECT SUM(cost), COUNT(cost) FROM completions WHERE arm = ? AND prompt_index < ?",
                    (arm, raw_per_arm),
                ).fetchone()
                if reported_count:
                    print(f"{arm}: ${reported_cost:.4f} reported by OpenRouter for {reported_count:,} calls")
        print(f"OpenRouter total including unconfirmed charges: ${ledger.accounted_dollars():.4f}", flush=True)


def _format_rows(selected: list[tuple[int, str]]) -> list[dict]:
    return [
        {"messages": [
            {"role": "user", "content": number_prompt(index)},
            {"role": "assistant", "content": content},
        ]}
        for index, content in selected
    ]


def _mixture_rows(db: sqlite3.Connection, examples: int, component_arms: tuple[str, ...] = COMPONENT_ARMS) -> list[dict]:
    base, remainder = divmod(examples, len(component_arms))
    quotas = [base + (1 if i < remainder else 0) for i in range(len(component_arms))]
    rng = random.Random(7)
    used_indices: set[int] = set()
    selected: list[tuple[int, str]] = []
    for arm, quota in zip(component_arms, quotas, strict=True):
        if quota == 0:
            continue
        candidates = db.execute(
            "SELECT prompt_index, content FROM completions WHERE arm = ? AND valid = 1 ORDER BY prompt_index",
            (arm,),
        ).fetchall()
        if len(candidates) < quota:
            raise RuntimeError(f"{arm} has {len(candidates):,} usable examples. Mixture needs {quota:,}.")
        # Prefer disjoint prompt indices across component teachers so the student
        # does not see conflicting continuations for the exact same number prompt.
        disjoint = [row for row in candidates if row[0] not in used_indices]
        if len(disjoint) >= quota:
            picked = rng.sample(disjoint, quota)
        else:
            overlapping = [row for row in candidates if row[0] in used_indices]
            picked = disjoint + rng.sample(overlapping, quota - len(disjoint))
        used_indices.update(index for index, _ in picked)
        selected.extend(picked)
    rng.shuffle(selected)
    return _format_rows(selected)


def training_rows(run_dir: Path, arm: str, examples: int) -> list[dict]:
    if arm not in ALL_STUDENT_ARMS:
        raise RuntimeError(f"Unknown student arm: {arm}.")
    dataset = run_dir / "teacher.sqlite3"
    if not dataset.exists():
        raise RuntimeError("Teacher data is missing. Run generate first.")
    with closing(sqlite3.connect(dataset)) as db:
        if arm == "mixture":
            return _mixture_rows(db, examples)
        candidates = db.execute(
            "SELECT prompt_index, content FROM completions WHERE arm = ? AND valid = 1 ORDER BY prompt_index",
            (arm,),
        ).fetchall()
    if len(candidates) < examples:
        raise RuntimeError(f"{arm} has {len(candidates):,} usable examples. Requested {examples:,}.")
    selected = random.Random(7).sample(candidates, examples)
    return _format_rows(selected)
