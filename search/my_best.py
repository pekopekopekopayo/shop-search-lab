"""키워드 + 벡터 섞기 검색. 두 점수를 상품 단위로 묶은 뒤 섞는다.

먼저 python db/load_chunks.py, python db/load_vectors.py 로 조각과 벡터를 DB에 넣어 둔다.

1. 키워드 점수: 질문 단어 중 한 조각에 함께 들어 있는 단어의 비율 (0~1). 상품의 조각 중 가장 높은 값.
   단어마다 IDF 무게를 준다. 여러 상품에 흔히 나오는 말('것', '수')은 가볍게, 드문 말('패딩')은 무겁게 센다.
   문장 부호는 떼고, 상품 글 어디에도 없는 단어는 끝의 조사를 떼어 다시 찾는다. ('바지는' → '바지')
2. 벡터 점수: 질문과 가장 가까운 조각의 유사도 (1 - 거리). 상품의 조각 중 가장 높은 값.
3. 최종 점수 = KEYWORD_WEIGHT * 키워드 점수 + (1 - KEYWORD_WEIGHT) * 벡터 점수
4. 가격 조건('2만 원 이하', '10만 원 넘는', '가장 비싼')은 질문에서 떼어 products 표의 가격으로 거르거나 정렬한다.
   임베딩은 숫자 조건을 잘 못 다루기 때문이다.
5. 리랭커: 위에서 고른 상위 RERANK_N 개 상품의 상세 페이지를 리랭커 모델이 질문과 함께 읽고 순서를 다시 매긴다.
   임베딩은 질문과 글을 따로 숫자로 바꿔 비교하지만, 리랭커는 둘을 한꺼번에 읽어 더 정확하다. 대신 느리다.
   '가장 비싼/싼' 질문은 가격순을 지키려고 다시 매기지 않는다.

조각 단위로 섞으면 같은 상품이 여러 번 나와 순위가 엉키므로, 상품마다 점수 하나로 묶은 뒤 섞는다.
"""

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentence_transformers import CrossEncoder  # noqa: E402

from chunk import header, load_products  # noqa: E402
from search.vector import conn, embed_query  # noqa: E402  (DB 연결과 임베딩 모델을 같이 쓴다)

KEYWORD_WEIGHT = 0.3  # 키워드 점수를 섞는 비율. 0이면 벡터만, 1이면 키워드만
USE_IDF = True        # False 로 두면 모든 단어를 같은 무게(1)로 센다
RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"  # 한국어로 더 학습한 무료 리랭커 (약 2.3GB)
RERANK_N = 10         # 리랭커로 다시 매길 상위 상품 수. 0이면 리랭커를 쓰지 않는다
JOSA = ("에서", "으로", "에게", "까지", "부터", "처럼", "은", "는", "이", "가", "을", "를", "에", "로", "와", "과", "도", "만", "의")  # 긴 것부터
SORT_POOL = 5         # '가장 비싼/싼' 질문에서 가격을 비교할 후보 수 (질문 단어가 다 들어 있는 상품이 없을 때)

# 가격 조건 읽기: '2만 원 이하', '만 원 안쪽', '10만 원 넘는', '5천원 미만', '30,000원 이상'
UNITS = {"만": 10000, "천": 1000}
UPPER_WORDS = {"이하", "안쪽", "아래", "미만", "까지", "안으로", "내"}   # 최대 가격
LOWER_WORDS = {"이상", "넘는", "넘게", "넘은", "초과", "부터", "위", "넘"}  # 최소 가격
PRICE_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)?\s*(?P<unit>만|천)?\s*원\s*"
    rf"(?P<dir>{'|'.join(sorted(UPPER_WORDS | LOWER_WORDS, key=len, reverse=True))})\S*"
)
SORT_RE = re.compile(r"(가장|제일)\s*(?P<word>비싼|싼|저렴한)")


def idf(word: str) -> float:
    """단어의 IDF 무게. 그 단어가 들어 있는 상품이 적을수록 크다. 모든 상품에 있으면 0."""
    n_products = conn.execute("SELECT count(*) FROM products").fetchone()[0]
    df = conn.execute(
        "SELECT count(DISTINCT product_id) FROM chunks WHERE body LIKE ?", (f"%{word}%",)
    ).fetchone()[0]
    return math.log((n_products + 1) / (df + 1))


def appears(word: str) -> bool:
    """단어가 조각 글 어딘가에 들어 있는지 본다."""
    return conn.execute("SELECT 1 FROM chunks WHERE body LIKE ? LIMIT 1", (f"%{word}%",)).fetchone() is not None


def clean_word(word: str) -> str:
    """문장 부호를 떼고, 상품 글에 없는 단어면 끝의 조사를 떼어 본다. ('바지는' → '바지', '있는' 은 글에 있으니 그대로)"""
    word = word.strip("?!.,~")
    if not word or appears(word):
        return word
    for josa in JOSA:
        stem = word.removesuffix(josa)
        if stem != word and len(stem) >= 2 and appears(stem):
            return stem
    return word


def keyword_scores(query: str) -> dict[str, float]:
    """상품마다 '한 조각에 들어 있는 질문 단어의 무게 합 / 전체 무게 합' 중 가장 큰 값을 돌려준다."""
    words = [w for w in (clean_word(w) for w in query.split()) if w]
    weights = [idf(w) if USE_IDF else 1.0 for w in words]
    if sum(weights) == 0:
        return {}
    hit = " + ".join("(body LIKE ?) * ?" for _ in words)
    params = [x for w, wt in zip(words, weights) for x in (f"%{w}%", wt)]
    rows = conn.execute(f"SELECT product_id, max({hit}) FROM chunks GROUP BY product_id", params).fetchall()
    return {pid: best / sum(weights) for pid, best in rows}


def vector_scores(query: str) -> dict[str, float]:
    """상품마다 질문과 가장 가까운 조각의 유사도(1 - 거리)를 돌려준다."""
    n_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    rows = conn.execute(
        """SELECT c.product_id, v.distance
           FROM chunks_vec v JOIN chunks c ON c.id = v.rowid
           WHERE v.embedding MATCH ? AND k = ?""",
        (embed_query(query), n_chunks),
    ).fetchall()
    scores: dict[str, float] = {}
    for pid, distance in rows:
        scores[pid] = max(scores.get(pid, 0.0), 1 - distance)
    return scores


def parse_price(query: str) -> tuple[int | None, int | None, str | None, str]:
    """질문에서 가격 조건을 꺼낸다. (최소 가격, 최대 가격, 정렬, 조건을 뗀 질문)을 돌려준다.

    예: '2만 원 이하 반려동물 용품' → (None, 20000, None, '반려동물 용품')
        '가장 비싼 유모차'          → (None, None, 'desc', '유모차')
    """
    low = high = sort = None
    m = PRICE_RE.search(query)
    if m:
        number = float(m.group("num").replace(",", "")) if m.group("num") else 1
        price = int(number * UNITS.get(m.group("unit") or "", 1))
        if m.group("dir") in UPPER_WORDS:
            high = price
        else:
            low = price
        query = query.replace(m.group(0), " ")
    s = SORT_RE.search(query)
    if s:
        sort = "desc" if s.group("word") == "비싼" else "asc"
        query = query.replace(s.group(0), " ")
    return low, high, sort, " ".join(query.split())


def products_in_price(low: int | None, high: int | None) -> set[str]:
    """products 표에서 가격 조건에 맞는 상품 ID를 고른다."""
    rows = conn.execute(
        "SELECT id FROM products WHERE price >= ? AND price <= ?",
        (low if low is not None else 0, high if high is not None else 10**12),
    ).fetchall()
    return {pid for (pid,) in rows}


def hybrid_scores(query: str) -> tuple[dict[str, float], dict[str, float]]:
    """상품마다 섞은 점수와 키워드 점수를 돌려준다."""
    kw = keyword_scores(query)
    vec = vector_scores(query)
    total = {
        pid: KEYWORD_WEIGHT * kw.get(pid, 0.0) + (1 - KEYWORD_WEIGHT) * vec.get(pid, 0.0)
        for pid in vec.keys() | kw.keys()
    }
    return total, kw


def sort_by_price(ranked: list[str], kw: dict[str, float], sort: str) -> list[str]:
    """'가장 비싼/싼' 질문: 질문 단어가 모두 들어 있는 상품(없으면 상위 몇 개) 중에서 가격순으로 놓는다."""
    pool = [pid for pid in ranked if kw.get(pid, 0.0) > 0.999] or ranked[:SORT_POOL]
    prices = dict(conn.execute("SELECT id, price FROM products").fetchall())
    pool.sort(key=prices.get, reverse=(sort == "desc"))
    return pool + [pid for pid in ranked if pid not in pool]


reranker = CrossEncoder(RERANK_MODEL)


def load_page_texts() -> dict[str, str]:
    """리랭커에게 보여 줄 상품별 글: [머리말] + 상세 페이지 (모든 상품에 비슷한 배송·교환 안내는 뺀다)."""
    products = load_products()
    texts = {}
    for pid, body in conn.execute("SELECT product_id, body FROM pages"):
        main = body.split("## 배송과 교환")[0]
        texts[pid] = f"{header(products[pid])} {' '.join(main.split())}"
    return texts


PAGE_TEXTS = load_page_texts()


def rerank(query: str, ranked: list[str]) -> list[str]:
    """상위 RERANK_N 개 상품을 리랭커 점수 순으로 다시 놓는다. 나머지는 원래 순서대로 뒤에 붙인다."""
    top = ranked[:RERANK_N]
    if not top:
        return ranked
    scores = reranker.predict([(query, PAGE_TEXTS[pid]) for pid in top])
    order = [pid for _, pid in sorted(zip(scores, top), key=lambda x: -x[0])]
    return order + ranked[RERANK_N:]


def search(query: str, k: int = 5) -> list[str]:
    """가격 조건으로 거르고, 키워드·벡터 점수를 섞어 고른 뒤, 상위 상품을 리랭커로 다시 줄 세워 k개를 돌려준다."""
    low, high, sort, rest = parse_price(query)
    total, kw = hybrid_scores(rest or query)
    ranked = sorted(total, key=total.get, reverse=True)
    if low is not None or high is not None:
        allowed = products_in_price(low, high)
        ranked = [pid for pid in ranked if pid in allowed]
    if sort:
        ranked = sort_by_price(ranked, kw, sort)
    elif RERANK_N:
        ranked = rerank(rest or query, ranked)
    return ranked[:k]
