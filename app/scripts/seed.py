"""Seeds `tours` (structured, unembedded) and `policy_chunks` (chunked +
embedded) from data/tours.json and data/policies/*.md.

Idempotent: clears each table before reinserting, so reruns don't pile
up duplicates. Run directly: `uv run python -m app.scripts.seed`.
"""

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.db import close_pool, get_pool, init_pool  # noqa: E402
from app.rag.chunking import chunk_markdown  # noqa: E402
from app.rag.embeddings import embed_documents  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


async def seed_tours(conn) -> None:
    tours = json.loads((DATA_DIR / "tours.json").read_text(encoding="utf-8"))

    async with conn.cursor() as cur:
        await cur.execute("delete from tours")
        for tour in tours:
            await cur.execute(
                """
                insert into tours
                    (title, country, location, days, budget_twd, suitable_for, summary,
                     itinerary, capacity, enrolled_count, cost_price_twd)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    tour["title"],
                    tour["country"],
                    tour["location"],
                    tour["days"],
                    tour["budget_twd"],
                    tour["suitable_for"],
                    tour["summary"],
                    json.dumps(tour["itinerary"]),
                    tour["capacity"],
                    tour["enrolled_count"],
                    tour["cost_price_twd"],
                ),
            )
    await conn.commit()
    print(f"Seeded {len(tours)} tours.")


# Curated per-document topic tags -- deliberately allowed to overlap
# (force-majeure is tagged 退款 too, since it genuinely discusses refund
# handling) rather than being a 1:1 relabeling of document_slug. See
# db/schema.sql's comment on policy_chunks.tags for why this exists.
POLICY_TAGS: dict[str, list[str]] = {
    "cancellation": ["退訂", "退款"],
    "force-majeure": ["不可抗力", "退款", "天災", "疫情"],
    "insurance": ["保險", "理賠"],
    "payment": ["付款", "訂金"],
    "preparation": ["行前準備", "證件"],
    "special-needs": ["特殊需求", "無障礙"],
    "visa": ["簽證", "證件"],
    "packing": ["打包", "穿著"],
}


# Topic tags for the official contract's articles, in the same vocabulary
# as POLICY_TAGS so filter_tags works across both. Every article also gets
# 定型化契約; articles not listed here carry only that.
CONTRACT_TAGS: dict[int, list[str]] = {
    4: ["行前準備"],
    5: ["付款", "訂金"],
    6: ["付款"],
    8: ["付款"],
    9: ["付款"],
    10: ["退款"],
    11: ["簽證", "證件"],
    12: ["退款"],
    13: ["退訂", "退款"],
    14: ["退訂", "退款"],
    15: ["不可抗力", "退款"],
    17: ["證件"],
    26: ["不可抗力"],
    29: ["退款"],
    31: ["保險", "理賠"],
}


def contract_records() -> list[tuple[str, str, str, int, list[str]]]:
    """One record per article of each official contract in
    data/contracts/ -- the article is the contract's natural chunk, so it
    isn't run through chunk_markdown. The heading stays in the embedded
    text because the article title is its strongest topic signal."""
    records: list[tuple[str, str, str, int, list[str]]] = []
    for path in sorted((DATA_DIR / "contracts").glob("*.json")):
        contract = json.loads(path.read_text(encoding="utf-8"))
        for art in contract["articles"]:
            n = art["number"]
            heading = f"第{n}條（{art['title']}）"
            records.append(
                (
                    f"contract-art-{n:02d}",
                    f"{contract['contract']} {heading}",
                    f"{heading}\n{art['body']}",
                    0,
                    ["定型化契約", *CONTRACT_TAGS.get(n, [])],
                )
            )
    return records


async def seed_policies(conn) -> None:
    md_files = sorted((DATA_DIR / "policies").glob("*.md"))

    records: list[tuple[str, str, str, int, list[str]]] = []  # slug, title, content, chunk_index, tags
    for path in md_files:
        text = path.read_text(encoding="utf-8").strip()
        lines = text.splitlines()
        if lines and lines[0].startswith("#"):
            title = lines[0].lstrip("#").strip()
            body = "\n".join(lines[1:]).strip()
        else:
            title = path.stem
            body = text

        for i, chunk in enumerate(chunk_markdown(body)):
            records.append((path.stem, title, chunk, i, POLICY_TAGS.get(path.stem, [])))

    contract = contract_records()
    records.extend(contract)

    embeddings = await embed_documents([r[2] for r in records])

    async with conn.cursor() as cur:
        await cur.execute("delete from policy_chunks")
        for (slug, title, content, idx, tags), embedding in zip(records, embeddings, strict=True):
            await cur.execute(
                """
                insert into policy_chunks (document_slug, title, content, chunk_index, embedding, tags)
                values (%s, %s, %s, %s, %s, %s)
                """,
                (slug, title, content, idx, embedding, tags),
            )
    await conn.commit()
    print(
        f"Seeded {len(records)} policy chunks: {len(records) - len(contract)} from {len(md_files)} "
        f"hand-written documents + {len(contract)} official contract articles."
    )


async def main() -> None:
    await init_pool()
    pool = get_pool()
    try:
        async with pool.connection() as conn:
            await seed_tours(conn)
            await seed_policies(conn)
    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
