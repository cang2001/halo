"""Validate archived feature slots and apply one model-supplied formula edit to each eligible slot."""

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from competition.forecast_pilot.formula_formats import check_proposal
from competition.forecast_pilot.pilot import FEATURE_LIMIT, parse_features
from competition.forecast_pilot.results.validity.audit_formulas import FENCE, inspect_infix, inspect_typed


@dataclass(frozen=True)
class _RepeatedKeys:
    keys: tuple[str, ...]
    slots: tuple[int, ...]


def _read_object(pairs):
    fields = dict(pairs)
    if len(fields) == len(pairs):
        return fields
    counts = Counter(key for key, _ in pairs)
    return _RepeatedKeys(
        tuple(sorted(key for key, count in counts.items() if count > 1)),
        tuple(value for key, value in pairs if key == "slot" and type(value) is int),
    )


def _reject_constant(token):
    raise ValueError(f"Nonstandard JSON number {token}")


def _read_json(text):
    if not isinstance(text, str):
        raise ValueError("Expected a JSON reply")
    answer = text.strip()
    fence = FENCE.fullmatch(answer)
    try:
        return json.loads(
            fence.group(1) if fence else answer, object_pairs_hook=_read_object, parse_constant=_reject_constant
        )
    except RecursionError as exc:
        raise ValueError("Reply exceeds the JSON nesting limit") from exc


def _reject_ambiguous(value):
    raise ValueError(f"Repeated JSON fields {', '.join(value.keys)}")


def _encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"), default=_reject_ambiguous)


def _validation(row, interface, has_external):
    verdict = check_proposal(_encode({"features": [row]}), interface, has_external)
    details = set()
    if not verdict["valid"]:
        allowed = {"r", "market", "ext"} if has_external else {"r", "market"}
        inspect = inspect_typed if interface == "typed" else inspect_infix
        try:
            inspect(row["formula"], allowed, details)
        except RecursionError:
            details.add("Formula exceeds the nesting limit")
    return verdict, sorted(details)


def _feedback(slots, interface, has_external):
    if all(slot["first_valid"] for slot in slots):
        return "All original formulas passed. Retain the locked slots."
    instructions = [
        'Edit the formulas in the requested slots of your preceding answer. Return a JSON object with one "repairs" '
        'array. Each entry has exactly the integer "slot" and its replacement "formula". Submit each requested slot '
        "once. Keep the original feature's intent. The runner preserves names, rationales, slot order and locked rows."
    ]
    for slot in slots:
        label = f"Slot {slot['slot']} ({slot['first']['name']})"
        if slot["first_valid"]:
            instructions.append(f"{label} is locked. Omit it from the reply.")
        else:
            reasons = [slot["first_error"], *slot["diagnostics"]]
            instructions.append(f"{label} needs a replacement. " + ". ".join(reasons) + ".")
    inputs = "r, market and ext" if has_external else "r and market"
    instructions.append(
        f"Use only the input series {inputs}. Names displayed in model diagnostics describe fitted features."
    )
    if interface == "infix":
        instructions.append("Return an infix expression string. Arithmetic permits +, -, *, / and parentheses.")
    else:
        instructions.append(
            "Return JSON prefix arrays. add, sub, mul and div take two operands. pos and neg take one. "
            "A named series is a string leaf. The first item of an array is an operator."
        )
    instructions.append(
        "abs and logabs take one argument. logabs(x) is log(abs(x)+1e-12). lag, mean, std, min, max and zscore take "
        "a series and a literal integer from 1 to 120. Numeric literals must be finite with magnitude at most 1000000. "
        "Each feature must have at least 100 finite observations and vary on the same synthetic probe."
    )
    return "\n".join(instructions)


def _plan_digest(interface, has_external, slots):
    return hashlib.sha256(_encode([interface, has_external, slots]).encode()).hexdigest()


def repair_plan(first_completion: str, interface: str, has_external: bool) -> dict:
    """Freeze unambiguous original rows and identify formula errors on the target-free probe."""
    if interface not in {"infix", "typed"} or type(has_external) is not bool:
        raise ValueError("Expected a known interface and boolean source availability")
    body = _read_json(first_completion)
    _encode(body)  # An ambiguous original cannot establish which expression or metadata to preserve.
    rows = body.get("features") if isinstance(body, dict) else None
    if not isinstance(rows, list) or not 1 <= len(rows) <= FEATURE_LIMIT:
        raise ValueError("Expected one or two original feature slots")
    if any(not isinstance(row, dict) or "formula" not in row for row in rows):
        raise ValueError("Each original slot requires a feature object with a formula")
    # The existing proposal parser checks the metadata across slots, including name uniqueness.
    parse_features(_encode({"features": [{**row, "formula": "r"} for row in rows]}))
    slots = []
    for position, row in enumerate(rows, 1):
        verdict, details = _validation(row, interface, has_external)
        slots.append(
            {
                "slot": position,
                "first": row,
                "first_valid": verdict["valid"],
                "first_error": verdict["error"],
                "diagnostics": details,
            }
        )
    return {
        "interface": interface,
        "has_external": has_external,
        "slots": slots,
        "plan_sha256": _plan_digest(interface, has_external, slots),
        "feedback": _feedback(slots, interface, has_external),
    }


def _mentioned_slots(entry):
    if isinstance(entry, _RepeatedKeys):
        return entry.slots
    if isinstance(entry, dict) and type(entry.get("slot")) is int:
        return (entry["slot"],)
    return ()


def _read_edits(reply, slots):
    edits, rejected, errors = {}, {}, []
    if reply is None:
        return edits, rejected, errors
    try:
        body = _read_json(reply)
        if isinstance(body, _RepeatedKeys):
            _reject_ambiguous(body)
        if not isinstance(body, dict) or set(body) != {"repairs"} or not isinstance(body["repairs"], list):
            raise ValueError('Expected one object with only a "repairs" array')
    except ValueError as exc:
        return edits, rejected, [f"Malformed repair envelope. {exc}"]
    entries = body["repairs"]
    mentions = Counter(slot for entry in entries for slot in _mentioned_slots(entry))
    for index, entry in enumerate(entries, 1):
        ids = _mentioned_slots(entry)
        if isinstance(entry, _RepeatedKeys):
            issue = f"Repair entry {index} repeats JSON fields {', '.join(entry.keys)}"
        elif not ids:
            issue = f"Repair entry {index} requires an integer slot"
        else:
            position = ids[0]
            if position not in slots:
                issue = f"Repair entry {index} refers to unknown slot {position}"
            elif slots[position]["first_valid"]:
                issue = f"Repair entry {index} targets locked slot {position}"
            elif mentions[position] > 1:
                issue = f"Slot {position} is repeated in the repair reply"
            elif set(entry) != {"slot", "formula"}:
                issue = f"Repair entry {index} for slot {position} requires exactly slot and formula"
            else:
                try:
                    _encode(entry["formula"])
                except ValueError as exc:
                    issue = f"Ambiguous or unrepresentable formula at slot {position}. {exc}"
                else:
                    edits[position] = entry["formula"]
                    continue
        if issue not in errors:
            errors.append(issue)
        for position in ids:
            if position in slots and not slots[position]["first_valid"]:
                rejected[position] = issue
    return edits, rejected, errors


def apply_repairs(plan: dict, reply: str | None, interface: str, has_external: bool) -> dict:
    """Apply distinct edits independently and return the accepted rows under partial and whole-set retention."""
    slots = plan["slots"]
    if (
        interface != plan["interface"]
        or type(has_external) is not bool
        or has_external != plan["has_external"]
        or _plan_digest(interface, has_external, slots) != plan["plan_sha256"]
    ):
        raise ValueError("Repair plan changed or belongs to another interface or source setting")
    indexed = {s["slot"]: s for s in slots}
    edits, rejected, protocol_errors = _read_edits(reply, indexed)
    results, features = [], []
    for slot in slots:
        position = slot["slot"]
        row = deepcopy(slot)
        row.update(final=None, final_valid=False, origin="unresolved", error=None)
        results.append(row)
        if slot["first_valid"]:
            candidate, origin = row["first"], "locked"
        elif position in edits:
            candidate = {**row["first"], "formula": edits[position]}
            origin = "repaired"
        else:
            row["error"] = rejected.get(position, f"No accepted repair entry for slot {position}")
            continue
        verdict, details = _validation(candidate, interface, has_external)
        if not verdict["valid"]:
            if origin == "locked":
                raise ValueError(f"Frozen probe result changed for locked slot {position}")
            row["error"] = ". ".join([verdict["error"], *details])
            continue
        row.update(final=deepcopy(candidate), final_valid=True, origin=origin)
        features.extend(verdict["features"])
    all_valid = len(features) == len(slots)
    return {
        "slots": results,
        "all_valid": all_valid,
        "features": features,
        "strict_features": deepcopy(features) if all_valid else [],
        "protocol_errors": protocol_errors,
    }
