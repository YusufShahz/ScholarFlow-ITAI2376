"""
tools.py
--------
External tools integrated into ScholarFlow:
1. search_web: Live web search via DuckDuckGo (ddgs) with automatic Wikipedia fallback.
2. export_research_report: APA/MLA citation formatter and Markdown report exporter.

All tools include structured try/except error handling and return JSON payloads.
"""

import datetime
import json
import os
import re
from typing import Dict, List

import wikipedia
from ddgs import DDGS
from langchain_core.tools import tool


@tool
def search_web(query: str) -> str:
    """
    Search the web for academic or factual sources.
    Uses DuckDuckGo (ddgs) as the primary backend and falls back to Wikipedia
    if DuckDuckGo fails, rate-limits, or returns no results.
    """
    # Primary backend: DuckDuckGo Search
    try:
        results = DDGS().text(query, max_results=4)
        if results:
            formatted = [
                {
                    "title": r.get("title", "Untitled"),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for r in results
            ]
            return json.dumps(
                {"status": "success", "source": "duckduckgo", "results": formatted}
            )
    except Exception:
        # Fall through to Wikipedia fallback on rate-limit or network error
        pass

    # Fallback backend: Wikipedia (auto_suggest=False prevents misrouted PageErrors)
    try:
        page = wikipedia.page(query, auto_suggest=False)
        summary = wikipedia.summary(query, sentences=4, auto_suggest=False)
        return json.dumps(
            {
                "status": "success",
                "source": "wikipedia_fallback",
                "results": [
                    {
                        "title": page.title,
                        "url": page.url,
                        "snippet": summary,
                    }
                ],
            }
        )
    except Exception as e:
        return json.dumps(
            {
                "status": "error",
                "source": None,
                "message": f"All search tools failed for query '{query}': {str(e)}",
            }
        )


@tool
def export_research_report(
    title: str, body: str, sources: List[Dict[str, str]], style: str = "APA"
) -> str:
    """
    Format verified citations in APA or MLA style and export the completed
    research report to a Markdown file inside the outputs/ directory.
    """
    try:
        os.makedirs("outputs", exist_ok=True)
        today = datetime.date.today().strftime("%B %d, %Y")
        citations = []

        for s in sources:
            s_title = s.get("title", "Untitled Source").strip()
            s_url = s.get("url", "").strip() or "URL unavailable"
            if style.upper() == "MLA":
                citations.append(f'- "{s_title}." Web. Accessed {today}. {s_url}')
            else:
                citations.append(
                    f"- {s_title}. (n.d.). Retrieved {today}, from {s_url}"
                )

        safe_slug = re.sub(r"[^a-z0-9_]+", "_", title.lower()).strip("_")[:40]
        filename = os.path.join("outputs", f"{safe_slug or 'research'}_report.md")

        # Avoid duplicate top-level headings if body already starts with '# '
        header = "" if body.lstrip().startswith("# ") else f"# {title}\n\n"
        full_md = (
            f"{header}{body.strip()}\n\n"
            f"## References ({style.upper()})\n"
            + ("\n".join(citations) if citations else "- No external sources recorded.")
            + "\n"
        )

        with open(filename, "w", encoding="utf-8") as f:
            f.write(full_md)

        return json.dumps(
            {
                "status": "success",
                "file": filename,
                "citation_count": len(citations),
                "style": style.upper(),
            }
        )
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Export failed: {str(e)}"})


TOOLS = [search_web, export_research_report]
