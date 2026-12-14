"""Parse bounded typed feature expressions and constrain Qwen token generation to compact ASCII JSON."""

import json
from functools import lru_cache
from weakref import WeakKeyDictionary

from competition.forecast_pilot.formula_formats import _compile_typed

_UNARY = ("abs", "logabs")
_BINARY = ("add", "sub", "mul", "div")
_ROLLING = ("lag", "mean", "std", "zscore")
_WINDOWS = (2, 5, 10, 22)
_DEPTH = 3
_WINDOW_CLOSE = -1
_START = frozenset({(_DEPTH,)})
_COMPLETE = frozenset({()})
_ALPHABET = frozenset('"[],0125rmarketext' + "".join(_UNARY + _BINARY + _ROLLING))
_tokenizers = WeakKeyDictionary()


def _inputs(has_external):
    if type(has_external) is not bool:
        raise ValueError("Expected boolean source availability")
    return ("r", "market", "ext") if has_external else ("r", "market")


def parse_expression(completion: str, has_external: bool) -> str:
    """Return canonical infix for exactly one JSON expression, accepting JSON whitespace and string escapes."""
    names = _inputs(has_external)
    if not isinstance(completion, str):
        raise ValueError("Expected one JSON expression")
    try:
        tree = json.loads(completion)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Expected one complete JSON expression. {exc}") from exc

    def validate(node, depth):
        if isinstance(node, str) and node in names:
            return
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            raise ValueError(f"Expected an input from {names} or an operator array")
        if depth == 0:
            raise ValueError(f"An expression admits at most {_DEPTH} nested operators")
        op = node[0]
        if op in _ROLLING and len(node) == 3:
            if type(node[2]) is not int or node[2] not in _WINDOWS:
                raise ValueError(f"{op} requires an integer window from {_WINDOWS}")
            validate(node[1], depth - 1)
        elif (op in _UNARY and len(node) == 2) or (op in _BINARY and len(node) == 3):
            for child in node[1:]:
                validate(child, depth - 1)
        else:
            raise ValueError(f"Unsupported operator or incorrect arity: {op!r}")

    validate(tree, _DEPTH)
    return _compile_typed(tree)


def _branches(stack, names):
    """Expand the next grammar symbol to literal characters followed by the remaining symbols."""
    head, *tail = stack
    tail = tuple(tail)
    if isinstance(head, str):
        yield head, tail
    elif head == _WINDOW_CLOSE:
        for window in _WINDOWS:
            yield f"{window}]", tail
    else:
        for name in names:
            yield f'"{name}"', tail
        if head:
            child = head - 1
            for op in _UNARY:
                yield f'["{op}",', (child, "]", *tail)
            for op in _BINARY:
                yield f'["{op}",', (child, ",", child, "]", *tail)
            for op in _ROLLING:
                yield f'["{op}",', (child, ",", _WINDOW_CLOSE, *tail)


@lru_cache(maxsize=8192)
def _characters(state, names):
    steps = {}
    for stack in state:
        if stack:
            for literal, tail in _branches(stack, names):
                following = (literal[1:], *tail) if len(literal) > 1 else tail
                steps.setdefault(literal[0], set()).add(following)
    return {char: frozenset(following) for char, following in steps.items()}


def _vocabulary(tokenizer):
    # Qwen's byte-level BPE represents printable ASCII characters literally. Exclude special IDs even if aliased.
    special = set(tokenizer.all_special_ids)
    candidates = [
        (piece, i)
        for piece, i in tokenizer.get_vocab().items()
        if i not in special and piece and _ALPHABET.issuperset(piece)
    ]
    root, pieces = {}, set()
    for offset in range(0, len(candidates), 256):
        batch = candidates[offset : offset + 256]
        decoded = tokenizer.batch_decode(
            [[i] for _, i in batch], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for (piece, token_id), actual in zip(batch, decoded, strict=True):
            if actual != piece:
                continue
            pieces.add(piece)
            node = root
            for char in piece:
                node = node.setdefault(char, {})
            node.setdefault("", []).append(token_id)
    return root, pieces


def _can_spell(literal, pieces):
    offsets = {0}
    for end in range(1, len(literal) + 1):
        if any(literal[start:end] in pieces for start in offsets):
            offsets.add(end)
    return len(literal) in offsets


def _token_steps(trie, pieces, names):
    fragments = [f'"{x}"' for x in names] + [f'["{x}",' for x in _UNARY + _BINARY + _ROLLING]
    for fragment in [*fragments, ",", "]", *(f"{w}]" for w in _WINDOWS)]:
        if not _can_spell(fragment, pieces):
            raise ValueError(f"Tokenizer cannot spell the compact JSON grammar fragment {fragment!r}")

    @lru_cache(maxsize=2048)
    def steps(state):
        result = {}

        def intersect(node, current):
            for char, following in _characters(current, names).items():
                if char not in node:
                    continue
                child = node[char]
                for token_id in child.get("", ()):
                    result[token_id] = following
                if child.keys() != {""} and following != _COMPLETE:
                    intersect(child, following)

        intersect(trie, state)
        return result

    return steps


def make_allowed_tokens(tokenizer, prompt_length: int, has_external: bool):
    """Build an HF prefix callback for compact, unescaped JSON with Qwen's printable ASCII token pieces.

    Every piece must advance the grammar. Pieces may span adjacent terminals. Generation owns the token
    budget and retains an incomplete expression if that budget expires before the grammar accepts EOS.
    """
    names = _inputs(has_external)
    if type(prompt_length) is not int or prompt_length < 0 or tokenizer.eos_token_id is None:
        raise ValueError("Expected a nonnegative prompt length and a tokenizer EOS ID")
    if tokenizer not in _tokenizers:
        trie, pieces = _vocabulary(tokenizer)
        _tokenizers[tokenizer] = trie, pieces, {}
    trie, pieces, modes = _tokenizers[tokenizer]
    if names not in modes:
        modes[names] = _token_steps(trie, pieces, names)
    steps = modes[names]
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id

    @lru_cache(maxsize=512)
    def prefix_state(ids):
        if not ids:
            return _START
        previous = prefix_state(ids[:-1])
        last = ids[-1]
        if (previous == _COMPLETE and last == eos) or (previous is None and last in {eos, pad}):
            return None  # A finished batch row can be padded while another row is still decoding.
        if previous is None or last not in steps(previous):
            raise ValueError("Generated token prefix is outside the expression grammar")
        return steps(previous)[last]

    def allowed(batch_id, input_ids):
        if len(input_ids) < prompt_length:
            raise ValueError("Generation prefix is shorter than the prompt")
        suffix = input_ids[prompt_length:]
        state = prefix_state(tuple(suffix.tolist() if hasattr(suffix, "tolist") else suffix))
        if state is None or state == _COMPLETE:
            return [eos]
        return sorted(steps(state))

    return allowed
