import pytest

from app.rag.contract_parser import chinese_numeral_to_int, parse_contract_articles


@pytest.mark.parametrize(
    ("numeral", "expected"),
    [("一", 1), ("十", 10), ("十三", 13), ("二十", 20), ("三十七", 37), ("四百三十六", 436), ("十\n三", 13)],
)
def test_chinese_numeral_to_int(numeral, expected):
    assert chinese_numeral_to_int(numeral) == expected


SAMPLE = """立契約書人
第一條（國外旅遊之意義）
    本契約所謂國外旅遊，係指到中華民國疆域以外其他國家或地
區旅遊。
2
第二條 （適用之範圍）
    甲方未準時集合者，乙方得依第
十三條之約定請求賠償。並適用民法第四百三十六條。
一、 第一款內容
跨行續寫的款文。協助處理。第三條（集合及出發時地）
    甲方應準時集合出發＿＿＿。
訂約人
甲方："""


def test_parses_glued_and_spaced_headers_and_ignores_cross_references():
    articles = parse_contract_articles(SAMPLE)

    assert [(a.number, a.title) for a in articles] == [
        (1, "國外旅遊之意義"),
        (2, "適用之範圍"),
        (3, "集合及出發時地"),
    ]


def test_rejoins_pdf_line_wraps_and_drops_page_numbers():
    first = parse_contract_articles(SAMPLE)[0]
    assert first.body == "本契約所謂國外旅遊，係指到中華民國疆域以外其他國家或地區旅遊。"


def test_list_items_stay_on_their_own_lines():
    second = parse_contract_articles(SAMPLE)[1]
    assert "\n一、 第一款內容跨行續寫的款文。協助處理。" in second.body


def test_last_article_stops_at_signature_block():
    last = parse_contract_articles(SAMPLE)[-1]
    assert "訂約人" not in last.body
    assert last.body.endswith("＿＿。")


def test_missing_article_fails_loudly_instead_of_truncating():
    broken = SAMPLE.replace("第二條 （適用之範圍）", "（適用之範圍）")
    with pytest.raises(ValueError, match="article 2"):
        parse_contract_articles(broken)
