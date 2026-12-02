"""Builds data/contracts/foreign_group_tour.json from the official
國外旅遊定型化契約範本 (交通部觀光署, 112-09-15 version) published on the
Executive Yuan's site.

The JSON is committed, like data/tours.json, so seeding never depends on
the government site being reachable and every seed uses the exact same
text. Rerun this only to pick up a new official version -- the parser
fails loudly if an article can't be parsed, so a changed layout can't
silently drop clauses.

Government-issued standard contract templates are published for the
industry to use; each article keeps its source URL and version so the
provenance travels with the text.

Run: `uv run python -m app.scripts.build_contract_corpus`
"""

import io
import json
from pathlib import Path

import httpx
from pypdf import PdfReader

from app.rag.contract_parser import parse_contract_articles

SOURCE_URL = "https://www.ey.gov.tw/File/597F29E887F20E95?A=C"
SOURCE_PAGE = "https://www.ey.gov.tw/Page/AABD2F12D8A6D561/42ae2f66-a5d6-4787-baf1-dcc5357dfdd5"
CONTRACT_NAME = "國外旅遊定型化契約範本"
VERSION = "中華民國112年9月8日觀業字第1123002067函修正，自112年9月15日生效"
OUT = Path(__file__).resolve().parent.parent.parent / "data" / "contracts" / "foreign_group_tour.json"
USER_AGENT = "agentic-rag-fastapi corpus builder (portfolio project; github.com/YouyuLisng/agentic-rag-fastapi)"


def main() -> None:
    resp = httpx.get(SOURCE_URL, headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=30)
    resp.raise_for_status()
    reader = PdfReader(io.BytesIO(resp.content))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)

    articles = parse_contract_articles(text)
    payload = {
        "contract": CONTRACT_NAME,
        "version": VERSION,
        "source_url": SOURCE_URL,
        "source_page": SOURCE_PAGE,
        "articles": [{"number": a.number, "title": a.title, "body": a.body} for a in articles],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(articles)} articles to {OUT.relative_to(OUT.parent.parent.parent)}")


if __name__ == "__main__":
    main()
