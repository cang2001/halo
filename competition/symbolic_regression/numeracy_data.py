"""Generate pinned Number Cookbook tasks and grade single-number answers with exact arithmetic."""

import argparse
import hashlib
import importlib.util
import json
import logging
import random
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

logger = logging.getLogger(__name__)

COOKBOOK_URL = "https://github.com/GraphPKU/number_cookbook"
COOKBOOK_COMMIT = "46aefaafb2651d5a14853c2c475f3f390b4be78b"
MODEL = "Qwen/Qwen3-14B"
MODEL_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
DOMAINS = ("Integer", "Float", "ScientificNotation")
OPERATIONS = ("max", "add", "sub", "multiply_hard")
STRATA = tuple(product(DOMAINS, OPERATIONS))
NUMBER_PATTERN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
MAX_NUMBER_CHARACTERS = 256
MAX_ANSWER_EXPONENT = 128
SYSTEM = (
    "Compute the requested numerical operation exactly. Return only a single number, without explanation, "
    "commas, units, JSON, code fences, or boxing. Decimal and scientific notation are allowed. "
    "Do not round the answer."
)


def parse_number(text: str) -> Fraction:
    """Parse one bounded decimal or scientific-notation token as an exact rational; reject surrounding prose."""
    if not isinstance(text, str):
        raise ValueError("A numeric answer must be text")
    text = text.strip()
    if len(text) > MAX_NUMBER_CHARACTERS or NUMBER_PATTERN.fullmatch(text) is None:
        raise ValueError("Expected exactly one decimal or scientific-notation number")
    exponent = re.search(r"[eE]([+-]?[0-9]+)$", text)
    if exponent and abs(int(exponent.group(1))) > MAX_ANSWER_EXPONENT:
        raise ValueError("Numeric exponent exceeds the verifier bound")
    return Fraction(Decimal(text))


def score_completion(text: str, example_or_answer: dict | str) -> float:
    """Return 1 only for one syntactically valid number exactly equal to the reference value, otherwise 0."""
    answer = example_or_answer["answer"] if isinstance(example_or_answer, dict) else example_or_answer
    expected = parse_number(answer)
    try:
        actual = parse_number(text)
    except ValueError:
        return 0.0
    return float(actual == expected)


def reward_function(completions: list, answer: list[str], **kwargs) -> list[float]:
    """Grade TRL text or one-message conversational completions with the same exact numeric verifier."""
    rewards = []
    for completion, expected in zip(completions, answer, strict=True):
        if isinstance(completion, list):
            completion = (
                completion[0].get("content") if len(completion) == 1 and isinstance(completion[0], dict) else None
            )
        rewards.append(score_completion(completion, expected))
    return rewards


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _module(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ImportError(f"Cannot load Number Cookbook module {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _load_cookbook(source: Path):
    source = source.resolve()
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != COOKBOOK_COMMIT:
        raise ValueError(f"Number Cookbook must be at pinned commit {COOKBOOK_COMMIT}; found {commit}")
    hashes = {}
    for relative in ("src/numbers_class.py", "src/task.py"):
        committed = subprocess.check_output(["git", "-C", str(source), "show", f"{commit}:{relative}"])
        if (source / relative).read_bytes() != committed:
            raise ValueError(f"Number Cookbook source differs from its pinned commit: {relative}")
        hashes[relative] = hashlib.sha256(committed).hexdigest()
    numbers = _module("numbers_class", source / "src/numbers_class.py")
    previous = sys.modules.get("numbers_class")
    sys.modules["numbers_class"] = numbers
    try:
        tasks = _module("_pinned_number_cookbook_task", source / "src/task.py")
    finally:
        if previous is None:
            del sys.modules["numbers_class"]
        else:
            sys.modules["numbers_class"] = previous
    return (
        numbers,
        tasks,
        {
            "repository": COOKBOOK_URL,
            "commit": commit,
            "license": "GPL-3.0",
            "source_sha256": hashes,
            "upstream_training": "src/text_model/benchmark_train.py and rfft_train.py use SFTTrainer, not GRPO.",
        },
    )


def _sample_number(number_class, length: int, rng: random.Random, max_exponent: int):
    for _ in range(10000):
        value = number_class.random_generate(length, random_rng=rng)
        if getattr(value, "exponent", 0) <= max_exponent:
            return value
    raise RuntimeError("Cannot sample a number within the configured exponent range")


def _exact_result(operation: str, a: Fraction, b: Fraction) -> Fraction:
    if operation == "max":
        return max(a, b)
    if operation == "add":
        return a + b
    if operation == "sub":
        return a - b
    if operation == "multiply_hard":
        return a * b
    raise ValueError(f"Unknown numerical operation {operation!r}")


def _fraction_key(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _example(numbers, tasks, domain: str, operation: str, length: int, rng: random.Random, max_exponent: int):
    number_class = numbers.NumberBasic.get_subclass(domain)
    raw = [
        _sample_number(number_class, length, rng, max_exponent),
        _sample_number(number_class, rng.randint(max(1, length - 1), length), rng, max_exponent),
    ]
    task = tasks.Task.auto_task(operation, domain)
    a, b = task.preprocess_data(raw)
    if max(getattr(a, "exponent", 0), getattr(b, "exponent", 0)) > max_exponent:
        return None
    left, right = a.to_string(), b.to_string()
    left_value, right_value = parse_number(left), parse_number(right)
    result = task.calc_result(a, b).to_string()
    exact = _exact_result(operation, left_value, right_value)
    if parse_number(result) != exact:
        raise ArithmeticError(f"Upstream answer disagrees with exact arithmetic: {domain} {operation} {left}, {right}")
    pair = "|".join(_fraction_key(value) for value in sorted((left_value, right_value)))
    pair_hash = hashlib.sha256(pair.encode()).hexdigest()
    identity = hashlib.sha256(f"{domain}|{operation}|{pair}".encode()).hexdigest()
    instruction = task.instruction() + left + task.operator() + right + task.answer()
    return {
        "id": identity,
        "task": operation,
        "upstream_task": task.name(),
        "domain": domain,
        "difficulty": f"length-{length}",
        "requested_length": length,
        "operand_digit_parts": [a.digit_part, b.digit_part],
        "operand_pair_sha256": pair_hash,
        "operands": [left, right],
        "answer": result,
        "answer_fraction": _fraction_key(exact),
        "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}],
    }


def _generate_split(numbers, tasks, count: int, lengths: range, seed: int, split: str, seen: set, max_exponent: int):
    rng = random.Random(seed)
    rows = []
    lengths = tuple(lengths)
    for index in range(count):
        stratum = index % len(STRATA)
        domain, operation = STRATA[stratum]
        length = lengths[(index // len(STRATA) + stratum) % len(lengths)]
        for _ in range(10000):
            row = _example(numbers, tasks, domain, operation, length, rng, max_exponent)
            if row is not None and row["operand_pair_sha256"] not in seen:
                seen.add(row["operand_pair_sha256"])
                rows.append({**row, "split": split})
                break
        else:
            raise RuntimeError(f"Cannot generate a distinct example in {split}/{domain}/{operation}/{length}")
    rng.shuffle(rows)
    return rows


def export_dataset(
    cookbook_source: Path,
    output: Path,
    seed: int = 20261212,
    train_count: int = 1024,
    validation_count: int = 128,
    test_count: int = 256,
    longer_count: int = 128,
    min_digits: int = 2,
    max_digits: int = 6,
    longer_max_digits: int = 8,
    max_exponent: int = 6,
) -> dict:
    """Export balanced disjoint numeric tasks and frozen inference requests outside the checkout."""
    output = Path(output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose an output directory outside the checkout")
    if output.exists():
        raise FileExistsError(output)
    if min(train_count, validation_count, test_count, longer_count) < 0:
        raise ValueError("Split counts cannot be negative")
    if not 1 <= min_digits <= max_digits < longer_max_digits <= 20:
        raise ValueError("Require 1 <= min_digits <= max_digits < longer_max_digits <= 20")
    if not 1 <= max_exponent <= 30:
        raise ValueError("max_exponent must lie between 1 and 30; upstream scientific subtraction needs exponent 1")
    numbers, tasks, provenance = _load_cookbook(Path(cookbook_source))
    seen = set()
    split_counts = {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
        "test_longer": longer_count,
    }
    output.mkdir(parents=True)
    split_manifest = {}
    for split_index, (split, count) in enumerate(split_counts.items()):
        lengths = (
            range(max_digits + 1, longer_max_digits + 1)
            if split == "test_longer"
            else range(min_digits, max_digits + 1)
        )
        rows = _generate_split(numbers, tasks, count, lengths, seed + split_index, split, seen, max_exponent)
        path = output / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
        )
        requests_path = output / f"requests-{split}.json"
        _write_json(
            requests_path,
            {
                "model": MODEL,
                "revision": MODEL_REVISION,
                "samples_per_task": 1,
                "numeracy_split": split,
                "examples_sha256": _digest(path),
                "tasks": [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in rows],
            },
        )
        split_manifest[split] = {
            "file": path.name,
            "sha256": _digest(path),
            "requests_file": requests_path.name,
            "requests_sha256": _digest(requests_path),
            "rows": len(rows),
            "seed": seed + split_index,
            "stratum_counts": dict(sorted(Counter(f"{row['domain']}/{row['task']}" for row in rows).items())),
            "difficulty_counts": dict(
                sorted(Counter(f"{row['domain']}/{row['task']}/{row['difficulty']}" for row in rows).items())
            ),
        }
    manifest = {
        "schema": "number-cookbook-grpo-data-v1",
        "upstream": provenance,
        "generation": {
            "min_digits": min_digits,
            "max_digits": max_digits,
            "longer_min_digits": max_digits + 1,
            "longer_max_digits": longer_max_digits,
            "scientific_exponent_range": [0, max_exponent],
            "number_generation": "Upstream random_generate; scientific exponents restricted by rejection sampling.",
            "task_generation": "Upstream Task.auto_task, preprocess_data, calc_result, instruction and operator.",
            "length_semantics": "Integer total digits; Float decimal digits with 1..length integer digits; ScientificNotation mantissa decimal digits.",
            "operand_lengths": "First requested length L; second randomly L-1 or L (minimum 1); task preprocessing may change lengths.",
            "deduplication": "Exact unordered numeric operand pairs are globally unique across all splits, operations and representations.",
        },
        "verification": {
            "method": "Exact Fraction(Decimal(token)) equality, independently checked against operation semantics.",
            "format": "One decimal/scientific token only; equivalent numerical representations accepted; no prose or boxing.",
            "negative_numbers": "Not generated: upstream subtraction reorders inputs for nonnegative results.",
            "negative_scientific_exponents": "Not generated: upstream ScientificNotation rejects them.",
            "subunit_decimal_inputs": "Not generated by upstream Float.random_generate (integer part is at least 1).",
        },
        "splits": split_manifest,
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cookbook-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--validation-count", type=int, default=128)
    parser.add_argument("--test-count", type=int, default=256)
    parser.add_argument("--longer-count", type=int, default=128)
    parser.add_argument("--min-digits", type=int, default=2)
    parser.add_argument("--max-digits", type=int, default=6)
    parser.add_argument("--longer-max-digits", type=int, default=8)
    parser.add_argument("--max-exponent", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = export_dataset(**vars(args))
    logger.info(
        "Exported Number Cookbook examples: %s", {name: split["rows"] for name, split in manifest["splits"].items()}
    )


if __name__ == "__main__":
    main()
