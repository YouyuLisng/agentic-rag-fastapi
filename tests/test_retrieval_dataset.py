"""Integrity of the retrieval eval set against the actual corpus -- a typo
in an expected slug would otherwise score as a permanent silent miss."""

import json
from pathlib import Path

from app.eval.dataset import EVAL_CASES
from app.eval.run import rank_of_first_acceptable
from app.scripts.seed import contract_records

DATA = Path(__file__).resolve().parent.parent / "data"


def _corpus_slugs() -> set[str]:
    policies = {p.stem for p in (DATA / "policies").glob("*.md")}
    return policies | {slug for slug, *_ in contract_records()}


def test_every_expected_and_accepted_slug_exists():
    slugs = _corpus_slugs()
    for case in EVAL_CASES:
        assert case["expected_slug"] in slugs, case["query"]
        for extra in case.get("also_accept", []):
            assert extra in slugs, (case["query"], extra)


def test_queries_are_unique_and_set_is_fifty():
    queries = [c["query"] for c in EVAL_CASES]
    assert len(queries) == len(set(queries))
    assert len(queries) == 50


def test_contract_corpus_is_complete_and_tagged():
    contract = json.loads((DATA / "contracts" / "foreign_group_tour.json").read_text(encoding="utf-8"))
    numbers = [a["number"] for a in contract["articles"]]
    assert numbers == list(range(1, len(numbers) + 1))

    records = contract_records()
    assert len(records) == len(numbers)
    assert all("定型化契約" in tags for *_, tags in records)


def test_rank_counts_first_acceptable_document():
    retrieved = ["visa", "contract-art-13", "cancellation"]
    assert rank_of_first_acceptable(retrieved, {"cancellation", "contract-art-13"}) == 2
    assert rank_of_first_acceptable(retrieved, {"payment"}) is None
