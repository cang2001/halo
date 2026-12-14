"""Retrieve public dataset metadata for the German price experiment's search turn."""

import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ENDPOINT = "https://api.datacite.org/dois"


def _lookup(query):
    params = {"query": query, "resource-type-id": "dataset", "page[size]": 4, "fields[dois]": "titles,doi"}
    url = ENDPOINT + "?" + urlencode(params)
    request = Request(url, headers={"Accept": "application/vnd.api+json", "User-Agent": "HaloForecastPilot/1"})
    with urlopen(request, timeout=8) as response:
        raw = response.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("DataCite response exceeded the metadata limit")
    catalog = json.loads(raw)
    hits = []
    for item in catalog["data"][:4]:
        doi = item["id"]
        title = item["attributes"]["titles"][0]["title"]
        if re.fullmatch(r"10\.[0-9]{4,9}/[^\s<>]+", doi) and isinstance(title, str):
            title = " ".join("".join(c if c.isprintable() else " " for c in title).split())[:200]
            hits.append({"title": title, "url": "https://doi.org/" + doi})
    return {"request_url": url, "total": catalog["meta"]["total"], "results": hits}


def search_public_datasets(query: str) -> dict:
    """Try the model's wording first, then search titles by keyword if it returns no datasets."""
    query = " ".join(query.split())[:240]
    receipt = {"query": query, "results": [], "provider": "DataCite", "attempts": []}
    if not query:
        return {**receipt, "status": "empty_query"}
    terms = list(dict.fromkeys(re.findall(r"[a-zA-Z]{4,}", query.lower())))
    stop = {"from", "with", "that", "data", "dataset", "datasets", "historical", "hourly", "search", "time", "series"}
    terms = [t for t in terms if t not in stop][:12]
    searches = [query]
    if len(terms) > 1:
        searches.append("titles.title:(" + " OR ".join(terms) + ")")
    for search in searches:
        try:
            hit = _lookup(search)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            receipt["attempts"].append({"query": search, "error": type(exc).__name__ + ": " + str(exc)[:160]})
            return {**receipt, "status": "retrieval_error"}
        receipt["attempts"].append({"query": search, "request_url": hit["request_url"], "total": hit["total"]})
        receipt["results"] = hit["results"]
        if hit["results"]:
            break
    return {**receipt, "status": "ok"}
