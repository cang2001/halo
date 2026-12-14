"""Describe individual replies in a feature-generation trace using its original synthetic validator."""

import argparse
import ast
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from competition.forecast_pilot.formula_formats import check_proposal

WINDOWS = {"lag", "mean", "std", "min", "max", "zscore"}
UNARY = {"abs", "logabs"}
BINARY = {"add", "sub", "mul", "div"}
FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.I | re.S)


def literal(value):
    return repr(value)[:96] if isinstance(value, str | int | float | type(None)) else type(value).__name__


def numeric(value):
    return type(value) in (int, float) and abs(value) <= 1_000_000 and math.isfinite(value)


def check_window(op, value, detail):
    if type(value) is not int or not 1 <= value <= 120:
        detail.add(f"{op} window must be an integer 1..120; received {literal(value)}")
    elif value == 1 and op in {"std", "zscore"}:
        detail.add(f"{op} with a one-observation window has zero standard deviation")


def input_issue(name, allowed, detail):
    if name not in allowed:
        reason = "unavailable input" if name == "ext" else "unknown input"
        detail.add(f"{reason} {literal(name)}")


def inspect_typed(node, allowed, detail):
    if isinstance(node, str):
        input_issue(node, allowed, detail)
        return
    if not isinstance(node, list):
        if not numeric(node):
            detail.add(f"unsupported typed literal {literal(node)}")
        return
    if not node or not isinstance(node[0], str):
        detail.add("typed array has no operator name")
        return
    op, children = node[0], node[1:]
    if op in WINDOWS | BINARY:
        arity = 2
    elif op in UNARY | {"pos", "neg"}:
        arity = 1
    else:
        detail.add(f"unsupported typed operator {literal(op)}")
        arity = None
    if arity is not None and len(children) != arity:
        detail.add(f"{op} expects {arity} operands; received {len(children)}")
    for i, child in enumerate(children):
        if i == 1 and op in WINDOWS:
            check_window(op, child, detail)
        else:
            inspect_typed(child, allowed, detail)


def inspect_infix(expr, allowed, detail):
    if not isinstance(expr, str):
        detail.add(f"infix formula is a {type(expr).__name__}")
        return
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError) as exc:
        detail.add(f"infix parse error: {getattr(exc, 'msg', str(exc))}")
        return
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.add(node.func)
            op = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)[:96]
            if op not in WINDOWS | UNARY:
                detail.add(f"unsupported infix function {literal(op)}")
            else:
                arity = 2 if op in WINDOWS else 1
                if len(node.args) != arity or node.keywords:
                    detail.add(
                        f"{op} expects {arity} positional operands; received {len(node.args)} and {len(node.keywords)} keywords"
                    )
                if op in WINDOWS and len(node.args) >= 2:
                    arg = node.args[1]
                    check_window(
                        op,
                        arg.value if isinstance(arg, ast.Constant) else ast.unparse(arg),
                        detail,
                    )
        elif isinstance(node, ast.Name) and node not in calls:
            input_issue(node.id, allowed, detail)
        elif isinstance(node, ast.Constant) and not numeric(node.value):
            detail.add(f"unsupported infix literal {literal(node.value)}")
        elif isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            detail.add(f"unsupported infix operator {type(node.op).__name__}")
        elif isinstance(node, ast.UnaryOp) and not isinstance(node.op, (ast.UAdd, ast.USub)):
            detail.add(f"unsupported unary operator {type(node.op).__name__}")
        elif isinstance(
            node,
            (
                ast.Attribute,
                ast.Subscript,
                ast.Compare,
                ast.IfExp,
                ast.List,
                ast.Dict,
                ast.BoolOp,
            ),
        ):
            detail.add(f"unsupported infix syntax {type(node).__name__}")


def complete_prefix_rows(text):
    """Read only complete row values in an unambiguous leading feature array of malformed JSON."""
    prefix = re.match(r'(?:```(?:json)?\s*)?\{\s*"features"\s*:\s*\[\s*', text, re.I)
    if not prefix:
        return []
    decoder = json.JSONDecoder()
    pos = prefix.end()
    rows = []
    while pos < len(text):
        try:
            value, pos = decoder.raw_decode(text, pos)
        except (ValueError, RecursionError):
            break
        rows.append(value)
        rest = re.match(r"\s*,\s*", text[pos:])
        if not rest:
            break
        pos += rest.end()
    return rows


def analyze_row(raw, task, turn, position, has_external):
    interface = task["interface"]
    checked = check_proposal(json.dumps({"features": [raw]}), interface, has_external)
    issues = set()
    if isinstance(raw, dict) and "formula" in raw:
        allowed = {"r", "market", *(["ext"] if has_external else [])}
        (inspect_typed if interface == "typed" else inspect_infix)(raw["formula"], allowed, issues)
    return {
        "ref": f"{task['id']}/{turn['kind']}/row-{position}",
        "individually_valid": checked["valid"],
        "probe_error": checked["error"],
        "observed_diagnostics": sorted(issues),
    }


def audit(raw_trace):
    trace = json.loads(raw_trace)
    totals = defaultdict(Counter)
    cases, keep_turns = [], []
    for task in trace["tasks"]:
        interface = task["interface"]
        has_external = task.get("source_record") is not None
        for turn in task["turns"]:
            kind = turn["kind"]
            if kind not in {"features", "repair"}:
                continue
            ref = f"{task['id']}/{kind}"
            recorded = turn.get("validation") or {}
            keep_request = recorded.get("kind") == "keep"
            if keep_request and recorded.get("valid") is True:
                keep_turns.append({"ref": ref, "valid_acknowledgment": True})
                continue
            text = (turn.get("completion") or "").strip()
            fence = FENCE.fullmatch(text)
            answer = fence.group(1) if fence else text
            try:
                body = json.loads(answer)
                parse_error = None
            except (ValueError, RecursionError) as exc:
                body, parse_error = None, str(exc)
            rows = body.get("features") if isinstance(body, dict) else None
            is_array = isinstance(rows, list)
            fragments = complete_prefix_rows(text) if parse_error else []
            if keep_request and not is_array and not fragments:
                keep_turns.append(
                    {
                        "ref": ref,
                        "valid_acknowledgment": False,
                        "parse_error": parse_error,
                    }
                )
                continue
            stage = (
                "unexpected_formula_on_keep_request" if keep_request else ("first" if kind == "features" else "second")
            )
            summary = totals[(interface, stage)]
            summary["formula_turns"] += 1
            check = check_proposal(turn.get("completion"), interface, has_external)
            if "valid" in recorded and not keep_request and check["valid"] != recorded["valid"]:
                raise ValueError(f"Synthetic validation differs from recorded decision at {ref}")
            summary["valid_sets"] += int(check["valid"])
            row_audits = [
                analyze_row(row, task, turn, i, has_external)
                for i, row in enumerate(rows if is_array else fragments, 1)
            ]
            valid = sum(row["individually_valid"] for row in row_audits)
            if is_array:
                summary["parsed_rows"] += len(row_audits)
                summary["individually_valid_rows"] += valid
                summary["individually_invalid_rows"] += len(row_audits) - valid
                if not check["valid"]:
                    summary["valid_rows_in_invalid_sets"] += valid
                    summary["mixed_sets"] += int(0 < valid < len(row_audits))
            else:
                summary["malformed_json" if parse_error else "missing_feature_array"] += 1
                summary["complete_rows_in_malformed_envelopes"] += len(row_audits)
                summary["individually_valid_in_malformed_envelopes"] += valid
            cases.append(
                {
                    "ref": ref,
                    "interface": interface,
                    "stage": stage,
                    "set_valid": check["valid"],
                    "set_error": check["error"],
                    "json_error": parse_error,
                    "feature_array_decoded": is_array,
                    "at_output_token_limit": turn.get("output_tokens") is not None
                    and turn["output_tokens"] == turn.get("sampling", {}).get("max_new_tokens"),
                    "rows": row_audits,
                }
            )
    return {
        "scope": "Exploratory row-level diagnostics. Frozen selections are untouched. Rows parsed from malformed envelopes are counted separately; their total is unknown.",
        "trace_sha256": hashlib.sha256(raw_trace).hexdigest(),
        "trace_status": trace["status"],
        "summary": [
            {"interface": interface, "stage": stage, **counts} for (interface, stage), counts in sorted(totals.items())
        ],
        "keep_turns": keep_turns,
        "formula_turns": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.trace.resolve() == args.output.resolve():
        parser.error("The diagnostic output requires its own path")
    args.output.write_text(json.dumps(audit(args.trace.read_bytes()), allow_nan=False, indent=2) + "\n")
