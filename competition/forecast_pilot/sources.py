"""Public daily portfolio returns, versioned index sources, and causal feature expressions."""

import ast
import csv
import fcntl
import hashlib
import json
import operator
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip"
CBOE_CATALOG_URL = "https://www.cboe.com/tradable-products/vix/vix-historical-data"
MAX_STALENESS = pd.Timedelta(days=7)
MAX_DOWNLOAD_BYTES = 32 * 1024**2
_NAMES = frozenset({"r", "market", "ext"})
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_WINDOWS = frozenset({"lag", "mean", "std", "min", "max", "zscore"})
_DATE_HEADERS = frozenset({"date", "tradedate", "tradingdate", "indexdate", "asofdate", "pricedate"})


def _write_atomic(path: Path, body: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(body)
            pending.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _snapshot(url: str, cache: Path) -> bytes:
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose a snapshot cache outside the checkout")
    directory = cache / "sources"
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()
    metadata = directory / f"{key}.json"
    with (directory / f"{key}.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if metadata.exists():
            info = json.loads(metadata.read_bytes())
            digest = info["sha256"]
            if info["url"] != url or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid snapshot metadata for {url}")
            payload = (directory / digest).read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Snapshot SHA-256 mismatch for {url}")
            return payload
        request = Request(url, headers={"User-Agent": "Halo-forecast-pilot/1.0"})
        with urlopen(request, timeout=30) as response:
            payload = response.read(MAX_DOWNLOAD_BYTES + 1)
        if not payload or len(payload) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Empty or oversized source at {url}")
        digest = hashlib.sha256(payload).hexdigest()
        info = {"url": url, "sha256": digest, "retrieved_at": datetime.now(UTC).isoformat()}
        _write_atomic(directory / digest, payload)
        _write_atomic(metadata, json.dumps(info, sort_keys=True).encode())
        return payload


def load_pinned_source(cache: Path, filename: str, url: str, sha256: str) -> Path:
    """Verify a cached public data file or atomically save the pinned download."""
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Choose a source cache outside the checkout")
    path = cache / filename
    cached = path.is_file()
    raw = path.read_bytes() if cached else _snapshot(url, cache)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Source SHA-256 mismatch for {filename}")
    if not cached:
        _write_atomic(path, raw)
    return path


def load_returns(cache: Path) -> pd.DataFrame:
    """Load daily French 49 value-weighted returns in decimal units, retaining missing observations."""
    with ZipFile(BytesIO(_snapshot(FRENCH_URL, cache))) as archive:
        files = [member for member in archive.infolist() if member.filename.lower().endswith(".csv")]
        if len(files) != 1 or files[0].file_size > 128 * 1024**2:
            raise ValueError("Expected one daily CSV in the French portfolio archive")
        lines = archive.read(files[0]).decode("utf-8-sig").splitlines()
    headers = [re.sub(r"[\s-]+", " ", line.strip().lower()) for line in lines]
    start = headers.index("average value weighted returns daily") + 1
    end = headers.index("average equal weighted returns daily", start)
    panel = pd.read_csv(StringIO("\n".join(lines[start:end])), index_col=0, skipinitialspace=True)
    panel.columns = panel.columns.str.strip()
    if len(panel.columns) != 49 or not panel.columns.is_unique or panel.empty:
        raise ValueError("Expected daily observations for 49 distinct industries")
    panel.index = pd.to_datetime(panel.index.astype(str), format="%Y%m%d", errors="raise")
    panel.index.name = "date"
    if not panel.index.is_unique or not panel.index.is_monotonic_increasing:
        raise ValueError("French portfolio dates must be unique and increasing")
    panel = panel.apply(pd.to_numeric, errors="raise")
    if np.isinf(panel.to_numpy()).any():
        raise ValueError("Nonfinite return in the French archive")
    return panel.mask(panel.isin([-99.99, -999.0])) / 100


def _csv_symbol(url: str) -> str | None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in {"cdn-api.cboe.com", "cdn.cboe.com", "www.cboe.com"}:
        return None
    if parts.username or parts.password or parts.port not in {None, 443}:
        return None
    filename = Path(unquote(parts.path)).name
    match = re.fullmatch(r"([a-z0-9][a-z0-9._-]*?)(?:_history|current|archive)?\.csv", filename, re.I)
    return match[1].upper() if match else None


class _CatalogParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.records: dict[str, dict[str, str]] = {}
        self.url = ""
        self.title: list[str] = []
        self.superscript = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href") or ""
            self.url = urldefrag(urljoin(CBOE_CATALOG_URL, href)).url
            self.title = []
        elif tag == "sup":
            self.superscript = True

    def handle_data(self, data: str) -> None:
        if self.url and not self.superscript:
            self.title.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "sup":
            self.superscript = False
        elif tag == "a":
            symbol = _csv_symbol(self.url)
            if symbol and self.url not in self.records:
                self.records[self.url] = {
                    "symbol": symbol,
                    "title": " ".join("".join(self.title).split()) or symbol,
                    "url": self.url,
                }
            self.url = ""


def load_catalog(cache: Path) -> list[dict]:
    """Discover the CSV links and their displayed titles on Cboe's historical index page."""
    parser = _CatalogParser()
    parser.feed(_snapshot(CBOE_CATALOG_URL, cache).decode("utf-8-sig"))
    parser.close()
    if not parser.records:
        raise ValueError("Cboe's historical index catalog contains no daily CSV links")
    records = sorted(parser.records.values(), key=lambda item: item["symbol"])
    if len({record["symbol"] for record in records}) != len(records):
        raise ValueError("Cboe's catalog has distinct CSV links for the same symbol")
    return records


def _header(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def load_external(record: dict, cache: Path, index: pd.DatetimeIndex) -> pd.Series:
    """Align the last published observation date strictly before each forecast day, up to seven days old."""
    symbol, url = record["symbol"], record["url"]
    if _csv_symbol(url) != symbol:
        raise ValueError("Expected a Cboe daily index CSV matching the catalog symbol")
    raw = _snapshot(url, cache).decode("utf-8-sig")
    stream = StringIO(raw)
    reader = csv.reader(stream)
    for row in reader:
        fields = [_header(word) for word in row]
        date_fields = [field for field in fields if field in _DATE_HEADERS]
        if date_fields:
            break
    else:
        raise ValueError(f"Missing date header for {symbol}")
    closes = [
        "close",
        _header(symbol) + "close",
        "closeprice",
        "closingvalue",
        _header(symbol),
        _header(symbol) + "index",
        "indexvalue",
        "indexlevel",
        "value",
        "last",
    ]
    close = next((field for field in closes if field in fields), None)
    if len(date_fields) != 1 or close is None or fields.count(close) != 1:
        raise ValueError(f"Expected an unambiguous date and close or index-value column for {symbol}")
    frame = pd.read_csv(stream, header=None, names=fields, usecols=[date_fields[0], close], na_values=[".", "--"])
    dates = pd.to_datetime(frame[date_fields[0]].astype(str).str.strip(), format="mixed", errors="raise")
    observed = pd.Series(pd.to_numeric(frame[close], errors="raise").to_numpy(dtype=float), index=dates).dropna()
    observed = observed.sort_index()
    if observed.empty or observed.index.has_duplicates or np.isinf(observed.to_numpy()).any():
        raise ValueError(f"Expected unique dated finite observations for {symbol}")
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
        raise ValueError("Expected dated forecast rows")
    # Comparing local calendar dates makes a close on the forecast day unavailable at any forecast hour.
    days = index.normalize().tz_localize(None)
    previous = observed.index.searchsorted(days, side="left") - 1
    valid = previous >= 0
    positions = previous[valid]
    values = np.full(len(index), np.nan)
    recent = (days[valid] - observed.index[positions]) <= MAX_STALENESS
    values[valid] = np.where(recent, observed.to_numpy()[positions], np.nan)
    return pd.Series(values, index=index, name=symbol)


def formula(expr: str, series: dict[str, pd.Series]) -> pd.Series:
    """Evaluate a bounded trailing-window expression. Std uses ddof=0; logabs(x) is log(abs(x)+1e-12)."""
    if not isinstance(expr, str) or len(expr) > 512:
        raise ValueError("Expected a feature expression of at most 512 characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Malformed feature expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Feature expression exceeds 80 syntax nodes")
    index = None

    def evaluate(node: ast.AST) -> pd.Series | float:
        nonlocal index
        if isinstance(node, ast.Name) and node.id in _NAMES and node.id in series:
            result = series[node.id]
            if (
                not isinstance(result, pd.Series)
                or not result.index.is_unique
                or not result.index.is_monotonic_increasing
            ):
                raise ValueError("Feature inputs require unique, ordered series")
            if index is not None and not result.index.equals(index):
                raise ValueError("Feature inputs must share a forecast index")
            index = result.index
            result = result.astype(float, copy=False)
        elif isinstance(node, ast.Constant) and type(node.value) in {float, int} and abs(node.value) <= 1_000_000:
            result = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            result = -value if isinstance(node.op, ast.USub) else value
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Div):
                if isinstance(right, pd.Series):
                    right = right.replace(0, np.nan)
                elif right == 0:
                    raise ValueError("Division by a scalar zero in feature expression")
            result = _BINARY[type(node.op)](left, right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in {"abs", "logabs"} and len(node.args) == 1:
                value = abs(evaluate(node.args[0]))
                result = value if name == "abs" else np.log(value + 1e-12)
            elif name in _WINDOWS and len(node.args) == 2:
                value = evaluate(node.args[0])
                window = node.args[1]
                if (
                    not isinstance(value, pd.Series)
                    or not isinstance(window, ast.Constant)
                    or type(window.value) is not int
                ):
                    raise ValueError(f"{name} requires a series and literal integer window")
                n = window.value
                if not 1 <= n <= 120:
                    raise ValueError("Window and lag lengths must be between 1 and 120")
                if name == "lag":
                    result = value.shift(n)
                else:
                    rolling = value.rolling(n, min_periods=n)
                    if name == "zscore":
                        scale = rolling.std(ddof=0)
                        result = (value - rolling.mean()) / scale.replace(0, np.nan)
                    elif name == "std":
                        result = rolling.std(ddof=0)
                    else:
                        result = getattr(rolling, name)()
            else:
                raise ValueError(f"Unknown function or incorrect argument count: {name}")
        else:
            raise ValueError("Unsupported feature expression or unavailable input")
        if np.isinf(result).any():
            raise ValueError("Nonfinite feature expression")
        return result

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = evaluate(tree.body)
    if not isinstance(result, pd.Series):
        raise ValueError("A feature expression must produce a series")
    return result.rename(expr)
