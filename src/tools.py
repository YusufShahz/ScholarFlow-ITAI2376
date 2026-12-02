"""Retrieve and assess source snippets, then format and export a research report."""

import datetime
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import wikipedia
from ddgs import DDGS
from langchain_core.tools import tool

from src.safety import validate_input


def assess_sources(rows, query):
    """Rank snippet relevance and attach simple publisher-type indicators."""
    terms = set(re.findall(r"\w{3,}", query.casefold()))
    sources = {}
    for row in rows:
        title = " ".join(str(row.get("title") or "Untitled source").split())
        url = str(row.get("url") or "").strip()
        snippet = " ".join(str(row.get("snippet") or "").split())
        try:
            parsed = urlsplit(url)
            host = parsed.hostname or ""
        except ValueError:
            continue
        if (
            parsed.scheme not in {"http", "https"}
            or not host
            or parsed.username is not None
            or re.search(r'[\s<>"\\]', url)
            or not snippet
        ):
            continue

        if host == "wikipedia.org" or host.endswith(".wikipedia.org"):
            publisher = "Community-edited overview"
        elif host.endswith((".gov", ".edu", ".ac.uk")):
            publisher = "Government or academic domain"
        elif host in {"doi.org", "arxiv.org"} or host.endswith(".arxiv.org"):
            publisher = "Research link or preprint"
        else:
            publisher = "Publisher requires manual review"

        matched = sorted(terms & set(re.findall(r"\w{3,}", f"{title} {snippet}".casefold())))
        sources.setdefault(url, {
            "title": title,
            "url": url,
            "snippet": snippet[:900],
            "publisher_signal": publisher,
            "matched_terms": matched,
        })
    return sorted(sources.values(), key=lambda source: -len(source["matched_terms"]))


@tool
def search_web(query: str) -> str:
    """Retrieve source snippets for a short public academic search query."""
    valid, message = validate_input(query)
    if not valid:
        return json.dumps({"status": "error", "message": message})

    try:
        results = DDGS(timeout=8).text(query, max_results=4, backend="duckduckgo", safesearch="on")
        sources = assess_sources([
            {"title": row.get("title"), "url": row.get("href"), "snippet": row.get("body")}
            for row in results
        ], query)
        if sources:
            return json.dumps({"status": "success", "source": "duckduckgo", "results": sources})
    except Exception:
        # A provider outage or malformed response should still allow fallback.
        pass

    try:
        rows = []
        for title in wikipedia.search(query, results=3):
            try:
                page = wikipedia.page(title, auto_suggest=False)
                snippet = page.summary.strip().split("\n", 1)[0]
                rows.append({"title": page.title, "url": page.url, "snippet": snippet})
            except (wikipedia.exceptions.PageError, wikipedia.exceptions.DisambiguationError):
                continue
        sources = assess_sources(rows, query)
        if sources:
            return json.dumps({
                "status": "success", "source": "wikipedia_fallback", "results": sources,
            })
    except Exception:
        pass
    return json.dumps({
        "status": "error", "message": "Search returned no usable evidence. Try a narrower topic.",
    })


@tool
def export_research_report(
    title: str, body: str, sources: list[dict], style: str = "APA",
) -> str:
    """Format the retrieved source inventory as a bibliography and save a Markdown report."""
    style = style.upper()
    if style not in {"APA", "MLA"} or not sources:
        return json.dumps({"status": "error", "message": "Export requires APA or MLA and retrieved sources."})

    date = datetime.date.today().strftime("%B %d, %Y")
    lines = []
    for source in sources:
        name = re.sub(r'([\\\[\]<>*_])', r'\\\1', source["title"])
        url = source["url"]
        if style == "MLA":
            entry = f'“{name}.” <{url}>. Accessed {date}.'
        else:
            entry = f"*{name}*. (n.d.). Retrieved {date}, from <{url}>"
        terms = ", ".join(source["matched_terms"]) or "none"
        lines.append(f"- {entry}\n  - {source['publisher_signal']}. Search terms matched: {terms}.")

    header = "" if body.lstrip().startswith("# ") else f"# {title}\n\n"
    report = (
        f"{header}{body.strip()}\n\n## References ({style})\n\n"
        + "\n".join(lines)
        + "\n\nPublisher type and keyword matches are screening signals. Review each source before citing it in coursework.\n"
    )
    folder = Path("outputs") / "runs"
    slug = re.sub(r"[^a-z0-9_]+", "_", title.lower()).strip("_")[:40] or "research"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=folder, prefix=f"{slug}_", suffix=".md", delete=False,
        ) as file:
            filename = file.name
            file.write(report)
    except OSError:
        return json.dumps({"status": "error", "message": "Could not write the report under outputs/runs."})
    return json.dumps({
        "status": "success", "file": filename, "report": report,
        "citation_count": len(sources), "style": style,
    })
