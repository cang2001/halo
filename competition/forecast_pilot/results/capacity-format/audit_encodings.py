"""Reinterpret ordinary translation replies under three fixed JSON encodings and replay the three numeric checks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from competition.forecast_pilot.diagnostic_grammar import _BINARY, _ROLLING, _UNARY, parse_expression
from competition.forecast_pilot.diagnostic_scores import _intent, _paths, _verified_rows
from competition.forecast_pilot.pilot import write_json

_ALIASES = {"+": "add", "-": "sub", "*": "mul", "/": "div"}


def _unique_fields(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("Repeated JSON object field")
    return parsed


def _operator(token, aliases):
    if not isinstance(token, str):
        raise ValueError("Expected a named operator")
    if token in _ALIASES:
        aliases.add(token)
        return _ALIASES[token]
    if token not in _BINARY + _ROLLING + _UNARY:
        raise ValueError(f"Unknown operator {token!r}")
    return token


def _nested(node, aliases):
    if isinstance(node, str):
        return node
    if not isinstance(node, list) or not node:
        raise ValueError("Expected an input or nested operator array")
    op = _operator(node[0], aliases)
    if len(node) != (2 if op in _UNARY else 3):
        raise ValueError(f"Incorrect arity for {op}")
    if op in _ROLLING:
        return [op, _nested(node[1], aliases), node[2]]
    return [op, *(_nested(child, aliases) for child in node[1:])]


def _flat(tokens, aliases):
    if not isinstance(tokens, list) or any(isinstance(t, list | dict) for t in tokens):
        raise ValueError("Expected a fully flat prefix token list")
    pos = 0

    def take():
        nonlocal pos
        if pos == len(tokens):
            raise ValueError("Prefix expression ended before its operands")
        value = tokens[pos]
        pos += 1
        return value

    def read():
        token = take()
        if token in ("r", "market", "ext"):
            return token
        op = _operator(token, aliases)
        left = read()
        if op in _UNARY:
            return [op, left]
        return [op, left, take() if op in _ROLLING else read()]

    tree = read()
    if pos != len(tokens):
        raise ValueError("Trailing tokens after the complete prefix expression")
    return tree


def _keyed(node, aliases):
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        raise ValueError("Expected an input or a keyed operator object")
    op = _operator(node.get("op"), aliases)
    keys = set(node)
    if op in _BINARY and keys == {"op", "left", "right"}:
        return [op, _keyed(node["left"], aliases), _keyed(node["right"], aliases)]
    if op in _ROLLING and keys == {"op", "expr", "window"}:
        return [op, _keyed(node["expr"], aliases), node["window"]]
    if op in _UNARY and (keys == {"op", "expr"} or keys == {"op", "right"}):
        return [op, _keyed(node["expr"] if "expr" in node else node["right"], aliases)]
    raise ValueError(f"Incorrect keyed fields for {op}")


def decode(raw, has_external):
    """Try nested, flat and keyed representations in order; keep the original grammar verdict."""
    try:
        value = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as exc:
        return {
            "encoding": None,
            "official_grammar_valid": False,
            "infix": None,
            "aliases": [],
            "errors": {"json": str(exc)},
        }
    try:
        expression = parse_expression(raw, has_external)
    except ValueError:
        pass
    else:
        return {
            "encoding": "nested_arrays",
            "official_grammar_valid": True,
            "infix": expression,
            "aliases": [],
            "errors": {},
        }
    errors = {}
    for name, convert in (("nested_arrays", _nested), ("flat_prefix", _flat), ("keyed_tree", _keyed)):
        aliases = set()
        try:
            tree = convert(value, aliases)
            expression = parse_expression(json.dumps(tree, allow_nan=False), has_external)
        except (ValueError, RecursionError) as exc:
            errors[name] = str(exc)
        else:
            return {
                "encoding": name,
                "official_grammar_valid": False,
                "infix": expression,
                "aliases": sorted(aliases),
                "errors": {},
            }
    return {"encoding": None, "official_grammar_valid": False, "infix": None, "aliases": [], "errors": errors}


def _counts(rows):
    return {
        "total": len(rows),
        "official_grammar_valid": sum(r["official_grammar_valid"] for r in rows),
        "interpretable": sum(r["infix"] is not None for r in rows),
        **{
            status: sum(r["status"] == status for r in rows)
            for status in ("numeric_match", "numeric_mismatch", "uninterpretable")
        },
        "by_accepted_encoding": dict(Counter(r["encoding"] for r in rows if r["encoding"] is not None)),
    }


def audit(requests_path, generations_path):
    requests_raw, generations_raw = requests_path.read_bytes(), generations_path.read_bytes()
    requests, trace = json.loads(requests_raw), json.loads(generations_raw)
    requests_digest = hashlib.sha256(requests_raw).hexdigest()
    if trace.get("status") != "complete":
        raise ValueError("The encoding audit requires the completed capacity-format trace")
    tasks, order, generated = _verified_rows(requests, trace, requests_digest)
    paths, rows = _paths(), []
    for model, task_id, mode in order:
        task = tasks[task_id]
        if mode != "free" or task["kind"] != "translation":
            continue
        original = generated[model, task_id, mode]
        raw = original["completion"]
        decoded = decode(raw, task["has_external"])
        row = {
            "model": model,
            "hub_id": original["hub_id"],
            "revision": original["revision"],
            "task_id": task_id,
            "mode": mode,
            "raw": raw,
            "reference": task["reference_formula"],
            **decoded,
        }
        if decoded["infix"] is None:
            row.update(status="uninterpretable", matches_all_three=None, numeric_paths=dict.fromkeys(paths))
        else:
            match, diagnostics = _intent(decoded["infix"], task["reference_formula"], paths)
            row.update(
                status="numeric_match" if match else "numeric_mismatch",
                matches_all_three=match,
                numeric_paths=diagnostics,
            )
        rows.append(row)
    if len(rows) != 12 or len({(r["model"], r["task_id"]) for r in rows}) != 12:
        raise ValueError("Expected twelve distinct ordinary-decoding translation replies")
    return {
        "scope": "Retrospective representation audit of the twelve ordinary-decoding translation replies. The original scoring protocol is unchanged.",
        "encodings": [
            "Nested arrays use the official feature grammar. Equivalent flat arrays take the nested label when both parse.",
            "Flat prefix lists contain only scalar tokens. Operator arities determine consumption and the entire list must be consumed.",
            "Keyed trees use op/left/right for binary operations, op/expr or op/right for unary operations, and op/expr/window for windows. Extra or duplicate fields invalidate a tree.",
        ],
        "binary_operator_aliases": _ALIASES,
        "rules": "The four symbol aliases apply only in operator position across all encodings. Every decoded tree passes the original parser with the original inputs, integer windows and depth limit. A null path means there was no expression to evaluate.",
        "requests_sha256": requests_digest,
        "generations_sha256": hashlib.sha256(generations_raw).hexdigest(),
        "counts": _counts(rows),
        "by_model": {m["label"]: _counts([r for r in rows if r["model"] == m["label"]]) for m in requests["models"]},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("requests", "generations", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {args.requests.resolve(), args.generations.resolve()}:
        parser.error("Choose a separate audit output path")
    write_json(args.output, audit(args.requests, args.generations))


if __name__ == "__main__":
    main()
