"""Parses the text of a Taiwanese 定型化契約範本 (standard-form contract
template) into one record per article (第N條), so each article can be
embedded as its own chunk -- a contract's natural semantic unit is the
article, not a fixed-size window.

PDF text extraction mangles the layout in two ways this has to survive:
article headers are sometimes glued to the end of the previous sentence
instead of starting a line (`...協助處理。第二十八條（...）`), and line
wraps split words and even article numbers mid-way. Headers are therefore
recognized anywhere in the text, but only accepted if their number is the
next one in sequence -- which is also what filters out in-body cross-
references such as `依第十三條之約定` or `民法第四百三十六條`.
"""

import re
from dataclasses import dataclass

_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_NUMERAL = "零一二三四五六七八九十百"

_HEADER = re.compile(rf"第\s*([{_NUMERAL}](?:\s*[{_NUMERAL}])*)\s*條\s*（([^）]{{1,60}}?)）")
_PAGE_NUMBER_LINE = re.compile(r"^\s*\d+\s*$")
_LIST_MARKER = re.compile(r"^(?:[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）)")
# Marks the signature block that follows the last article.
_SIGNATURE_MARKER = "訂約人"


@dataclass(frozen=True)
class ContractArticle:
    number: int
    title: str
    body: str


def chinese_numeral_to_int(numeral: str) -> int:
    s = re.sub(r"\s+", "", numeral)
    total = 0
    if "百" in s:
        hundreds, s = s.split("百", 1)
        total += (_DIGITS[hundreds] if hundreds else 1) * 100
    if "十" in s:
        tens, s = s.split("十", 1)
        total += (_DIGITS[tens] if tens else 1) * 10
    s = s.replace("零", "")
    if s:
        total += _DIGITS[s]
    return total


def _clean_body(raw: str) -> str:
    paragraphs: list[str] = []
    for line in raw.split("\n"):
        if not line.strip():
            continue
        starts_paragraph = line.startswith("  ") or bool(_LIST_MARKER.match(line.strip()))
        text = line.strip()
        if starts_paragraph or not paragraphs:
            paragraphs.append(text)
        else:
            # A PDF line wrap, not a real break -- rejoin without a space
            # (this is CJK text, where a space would be a spurious gap).
            paragraphs[-1] += text
    body = "\n".join(paragraphs)
    return re.sub(r"_{2,}", "＿＿", body)


def parse_contract_articles(text: str) -> list[ContractArticle]:
    lines = [ln for ln in text.split("\n") if not _PAGE_NUMBER_LINE.match(ln)]
    text = "\n".join(lines)

    headers: list[tuple[int, str, int, int]] = []  # number, title, start, end
    expected = 1
    highest_seen = 0
    for m in _HEADER.finditer(text):
        number = chinese_numeral_to_int(m.group(1))
        highest_seen = max(highest_seen, number)
        if number != expected:
            continue
        title = re.sub(r"\s+", "", m.group(2))
        headers.append((number, title, m.start(), m.end()))
        expected += 1

    if not headers:
        raise ValueError("no contract articles found")
    # A header-shaped match beyond the accepted run means an article in
    # between failed to parse -- fail loudly rather than silently dropping
    # everything after the gap.
    if highest_seen > headers[-1][0]:
        raise ValueError(f"article {headers[-1][0] + 1} could not be parsed (saw up to {highest_seen})")

    articles: list[ContractArticle] = []
    for i, (number, title, _start, end) in enumerate(headers):
        if i + 1 < len(headers):
            raw = text[end : headers[i + 1][2]]
        else:
            cut = text.find(_SIGNATURE_MARKER, end)
            raw = text[end:cut] if cut != -1 else text[end:]
        articles.append(ContractArticle(number=number, title=title, body=_clean_body(raw)))
    return articles
