"""Ground-truth eval set for search_knowledge's retrieval quality.

Each query is a traveler's paraphrase, not a copy of the source's own
wording (and never an article title), since the point is testing whether
retrieval generalizes past keyword overlap.

The knowledge base holds two kinds of documents: the 8 hand-written agency
policies and the 37 articles of the official 國外旅遊定型化契約範本
(contract-art-NN). Where both genuinely answer a question -- e.g. refund
tiers, which the agency policy and contract article 13 both cover --
`also_accept` lists the other correct documents, and a hit on any of them
counts. A document goes in also_accept only if it actually answers the
question, not merely shares its topic; questions about a detail only one
document states (refund timing, installment payments) accept only that one.

Several cases deliberately target near-identical contract articles that
differ in one decisive condition -- article 12 (the agency cancels) vs 13
(the traveler cancels) share the exact same compensation tiers; 14, 15
and 26 all concern force majeure, split by before vs during the trip;
28 vs 29 split by why the traveler left. That is real semantic confusion,
not a manufactured near-duplicate.
"""

from typing import NotRequired, TypedDict


class RetrievalCase(TypedDict):
    query: str
    expected_slug: str
    also_accept: NotRequired[list[str]]


EVAL_CASES: list[RetrievalCase] = [
    # -- hand-written agency policies --------------------------------
    {
        "query": "如果我出發前 10 天想取消行程,可以退多少錢?",
        "expected_slug": "cancellation",
        "also_accept": ["contract-art-13"],
    },
    {"query": "退款大概要多久才會拿到?", "expected_slug": "cancellation"},
    {
        "query": "如果我在國外受傷需要看醫生,保險有理賠嗎?",
        "expected_slug": "insurance",
        "also_accept": ["contract-art-31"],
    },
    {"query": "行李在機場丟了怎麼辦?", "expected_slug": "insurance", "also_accept": ["contract-art-27"]},
    {"query": "報名後多久要付訂金?", "expected_slug": "payment", "also_accept": ["contract-art-05"]},
    {"query": "可以用信用卡分期付款嗎?", "expected_slug": "payment"},
    {"query": "護照效期有什麼要求?", "expected_slug": "preparation"},
    {"query": "出發前會有行前說明會嗎?", "expected_slug": "preparation"},
    {"query": "我有素食需求,可以特別安排餐食嗎?", "expected_slug": "special-needs"},
    {"query": "帶嬰兒出遊有推車可以租嗎?", "expected_slug": "special-needs"},
    {
        "query": "如果出發前遇到颱風,行程會怎麼處理?",
        "expected_slug": "force-majeure",
        "also_accept": ["contract-art-14", "contract-art-15"],
    },
    {
        "query": "因為疫情取消行程,費用會退嗎?",
        "expected_slug": "force-majeure",
        "also_accept": ["contract-art-14", "contract-art-15"],
    },
    {"query": "去日本玩需要辦簽證嗎?", "expected_slug": "visa"},
    {"query": "去紐西蘭要準備什麼證件?", "expected_slug": "visa"},
    {"query": "去北海道旅遊要準備什麼衣物?", "expected_slug": "packing"},
    {"query": "去熱帶國家玩要注意防曬嗎?", "expected_slug": "packing"},
    # -- official 國外旅遊定型化契約範本 -----------------------------------
    {"query": "旅行社廣告上寫的內容,算不算契約的一部分?", "expected_slug": "contract-art-03"},
    {
        "query": "如果我出發當天遲到沒趕上集合,會怎麼算?",
        "expected_slug": "contract-art-04",
        "also_accept": ["contract-art-13", "cancellation"],
    },
    {"query": "團費的尾款最晚什麼時候要繳清?", "expected_slug": "contract-art-05", "also_accept": ["payment"]},
    {"query": "如果我一直沒付團費,旅行社可以直接取消我的報名嗎?", "expected_slug": "contract-art-06"},
    {"query": "團費裡面有包含領隊的服務費跟機場稅嗎?", "expected_slug": "contract-art-08"},
    {"query": "如果我想住單人房,要另外加錢嗎?", "expected_slug": "contract-art-08"},
    {"query": "給導遊和司機的小費有包含在團費裡嗎?", "expected_slug": "contract-art-09"},
    {"query": "行李超重的費用是誰要付?", "expected_slug": "contract-art-09"},
    {
        "query": "報名人數不夠沒辦法成團的話,旅行社最晚要多久前通知我?",
        "expected_slug": "contract-art-10",
        "also_accept": ["cancellation"],
    },
    {
        "query": "成團人數不足被取消,已經繳的錢可以轉到別的團嗎?",
        "expected_slug": "contract-art-10",
        "also_accept": ["cancellation"],
    },
    {"query": "旅行社最晚要在出發前幾天把機票和簽證資料交給我確認?", "expected_slug": "contract-art-11"},
    {
        "query": "如果是旅行社自己出問題導致出不了團,他們要賠我多少?",
        "expected_slug": "contract-art-12",
        "also_accept": ["cancellation"],
    },
    {
        "query": "出發前 35 天取消,要賠償多少比例的團費?",
        "expected_slug": "contract-art-13",
        "also_accept": ["cancellation"],
    },
    {
        "query": "出發前一天才說不去了,要付多少違約金?",
        "expected_slug": "contract-art-13",
        "also_accept": ["cancellation"],
    },
    {
        "query": "因為地震班機全部停飛沒辦法出發,雙方都不用賠償嗎?",
        "expected_slug": "contract-art-14",
        "also_accept": ["force-majeure"],
    },
    {
        "query": "要去的國家突然爆發戰亂,出發前可以解約嗎?",
        "expected_slug": "contract-art-15",
        "also_accept": ["contract-art-14", "force-majeure"],
    },
    {"query": "旅行社派的領隊沒有執業證,我可以要求賠償嗎?", "expected_slug": "contract-art-16"},
    {"query": "旅行社幫我辦簽證時把我的護照弄丟了,誰要負責?", "expected_slug": "contract-art-17"},
    {"query": "旅途中旅行社可以要求一直幫我保管護照嗎?", "expected_slug": "contract-art-17"},
    {"query": "我臨時不能去,可以把名額轉給朋友嗎?", "expected_slug": "contract-art-18"},
    {"query": "旅行社沒問我就把我轉到別家旅行社出團,這樣可以嗎?", "expected_slug": "contract-art-19"},
    {"query": "如果是國外當地合作的旅行社出包,台灣的旅行社要負責嗎?", "expected_slug": "contract-art-20"},
    {"query": "說好住五星飯店結果被換成較差的,可以求償嗎?", "expected_slug": "contract-art-22"},
    {"query": "旅行社沒幫我辦好簽證,導致我中途沒辦法跟團,怎麼處理?", "expected_slug": "contract-art-23"},
    {"query": "因為旅行社的疏失行程延誤了一整天,可以要求賠償嗎?", "expected_slug": "contract-art-24"},
    {"query": "領隊在旅途中把我丟包不管,旅行社要賠多少?", "expected_slug": "contract-art-25"},
    {
        "query": "旅遊途中遇到颱風行程被迫更改,多出來的費用要我付嗎?",
        "expected_slug": "contract-art-26",
        "also_accept": ["force-majeure"],
    },
    {"query": "搭乘的纜車故障害我受傷,該找誰負責?", "expected_slug": "contract-art-27"},
    {"query": "旅途中我想自己脫隊提早回台灣,可以退錢嗎?", "expected_slug": "contract-art-29"},
    {"query": "旅行中我的錢包被偷了,旅行社有義務幫忙處理嗎?", "expected_slug": "contract-art-30"},
    {"query": "旅行社有沒有規定一定要投保責任保險?", "expected_slug": "contract-art-31", "also_accept": ["insurance"]},
    {"query": "旅行社可以在途中臨時安排我們去購物站嗎?", "expected_slug": "contract-art-32"},
    {"query": "跟旅行社有糾紛談不攏,可以去哪裡申訴調解?", "expected_slug": "contract-art-34"},
    {"query": "旅行社會不會把我的個人資料提供給別人?", "expected_slug": "contract-art-35"},
]
