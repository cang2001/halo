"""Compare exact arithmetic and approximate numeric scale in saved paired evaluations."""

import argparse
import hashlib
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from statistics import median

from competition.symbolic_regression.numeracy_data import parse_number


def summarize(groups: list[dict]) -> dict:
    total = valid = exact = same_order = within_factor_two = within_one_percent = within_point_one_percent = 0
    nonzero = 0
    errors = []
    for group in groups:
        expected = parse_number(group["answer"])
        exponent = Decimal(group["answer"]).adjusted()
        for sample in group["samples"]:
            total += 1
            nonzero += expected != 0
            if sample["truncated"]:
                continue
            try:
                predicted = parse_number(sample["completion"])
            except ValueError:
                continue
            valid += 1
            correct = predicted == expected
            if sample["correct"] != correct:
                raise ValueError("Saved exact grade disagrees with numeric parsing")
            exact += correct
            if expected == 0:
                continue
            relative_error = abs((predicted - expected) / expected)
            errors.append(relative_error)
            within_one_percent += relative_error <= Fraction(1, 100)
            within_point_one_percent += relative_error <= Fraction(1, 1000)
            positive_ratio = predicted / expected
            within_factor_two += Fraction(1, 2) <= positive_ratio <= 2
            same_order += positive_ratio > 0 and Decimal(sample["completion"].strip()).adjusted() == exponent
    return {
        "questions": len(groups),
        "responses": total,
        "valid_untruncated_responses": valid,
        "nonzero_gold_responses": nonzero,
        "exact_correct": exact,
        "exact_accuracy_percent": 100 * exact / total,
        "same_sign_and_decimal_order_percent": 100 * same_order / nonzero if nonzero else None,
        "same_sign_within_factor_two_percent": 100 * within_factor_two / nonzero if nonzero else None,
        "relative_error_at_most_one_percent_rate": 100 * within_one_percent / nonzero if nonzero else None,
        "relative_error_at_most_point_one_percent_rate": 100 * within_point_one_percent / nonzero if nonzero else None,
        "median_relative_error_percent_valid_only": float(100 * median(errors)) if errors else None,
    }


def analyze(root: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    report = {
        "protocol": "Completed matched thinking-OFF evaluations; eight responses per question.",
        "definitions": {
            "arithmetic": "add, sub, multiply_hard; excludes max selection",
            "relative_error": "abs(predicted - gold) / abs(gold)",
            "same_decimal_order": "same sign and floor(log10(abs(predicted))) == floor(log10(abs(gold)))",
            "rate_denominator": "All nonzero-gold responses, including invalid/truncated responses as failures.",
            "median_denominator": "Valid, untruncated responses with nonzero gold only; coverage reported separately.",
            "interpretation": "Descriptive metrics on frozen held-out questions; no inference about internal algorithms.",
        },
        "models": {},
    }
    for size in ("14b", "32b"):
        paths = {"before": root / size / "base-score-verified.json", "after": root / size / "sft-score.json"}
        scores = {stage: json.loads(path.read_text()) for stage, path in paths.items()}
        for field in ("model", "revision", "dataset_manifest_sha256", "samples_per_question", "sampling", "seed", "gpu"):
            if scores["before"][field] != scores["after"][field]:
                raise ValueError(f"Unmatched evaluation field: {field}")
        identities = {
            stage: [{key: group[key] for key in ("id", "split", "domain", "task", "answer")} for group in score["groups"]]
            for stage, score in scores.items()
        }
        if identities["before"] != identities["after"]:
            raise ValueError("Evaluation questions or order differ")
        result = {"sources": {stage: hashlib.sha256(path.read_bytes()).hexdigest() for stage, path in paths.items()}}
        for stage, score in scores.items():
            grouped = {}
            for split in ("test", "test_longer"):
                rows = [group for group in score["groups"] if group["split"] == split]
                grouped[split] = summarize(rows)
                grouped[split + "_arithmetic"] = summarize([group for group in rows if group["task"] != "max"])
                for task in ("add", "sub", "multiply_hard"):
                    grouped[split + "_" + task] = summarize([group for group in rows if group["task"] == task])
                for domain in ("Integer", "Float", "ScientificNotation"):
                    grouped[split + "_multiply_hard_" + domain] = summarize(
                        [group for group in rows if group["task"] == "multiply_hard" and group["domain"] == domain]
                    )
            result[stage] = grouped
        report["models"][size] = result
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
