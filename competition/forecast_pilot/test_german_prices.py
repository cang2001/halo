import io
import json
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from competition.forecast_pilot import german_prices, german_sources


def test_search_replays_exact_query_and_broadens_only_empty_results(monkeypatch):
    urls = []

    def open_metadata(request, timeout):
        contents = [] if not urls else [{"id": "10.1234/energy", "attributes": {"titles": [{"title": "Data\nset"}]}}]
        urls.append(request.full_url)
        return io.BytesIO(json.dumps({"meta": {"total": len(contents)}, "data": contents}).encode())

    monkeypatch.setattr(german_sources, "urlopen", open_metadata)
    receipt = german_sources.search_public_datasets("German power plants")
    assert receipt["status"] == "ok"
    assert receipt["results"] == [{"title": "Data set", "url": "https://doi.org/10.1234/energy"}]
    assert [a["total"] for a in receipt["attempts"]] == [0, 1]
    assert parse_qs(urlparse(urls[0]).query)["query"] == ["German power plants"]
    assert all(urlparse(u).hostname == "api.datacite.org" for u in urls)


def test_failure_keeps_query_and_does_not_invent_sources(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(german_sources, "urlopen", offline)
    receipt = german_sources.search_public_datasets("German load forecasts")
    assert receipt["status"] == "retrieval_error" and receipt["results"] == []
    assert receipt["attempts"][0]["query"] == receipt["query"]


def test_previous_nordic_day_uses_corresponding_benchmark_slot_across_dst(tmp_path):
    index = pd.date_range("2016-03-26", periods=72, freq="h")
    path = tmp_path / "nordic.csv"
    pd.DataFrame({"Price": range(len(index))}, index=index).to_csv(path)
    requested = index[24:]
    result = german_prices.previous_nordic_price(path, requested)
    assert result.index.equals(requested) and list(result) == list(range(48))
    with pytest.raises(ValueError, match="Missing"):
        german_prices.previous_nordic_price(path, index[:24])


def test_cached_benchmark_requires_the_frozen_hash(tmp_path):
    (tmp_path / "DE.csv").write_bytes(b"different revision")
    with pytest.raises(ValueError, match="digest"):
        german_prices.benchmark_files(tmp_path)
