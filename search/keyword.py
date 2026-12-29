"""키워드 검색: 질문의 단어가 조각 글에 그대로 들어 있는지 SQLite LIKE 로 찾는다.

먼저 python db/load_chunks.py 로 data/chunks.json 의 조각을 chunks 표에 넣어 둔다.

점수 매기는 법
1. 질문을 띄어쓰기로 나눠 단어 목록을 만든다.
2. 조각마다 단어가 몇 개 들어 있는지 센다. (body LIKE '%단어%')
3. 상품마다 가장 많이 맞은 조각의 개수로 줄을 세운다. 같으면 단어가 들어 있는 조각이 많은 상품이 먼저.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.connect import connect  # noqa: E402

conn = connect()


def search(query: str, k: int = 5) -> list[str]:
    """질문의 단어가 많이 들어 있는 상품부터 k개의 ID를 돌려준다."""
    words = query.split()
    if not words:
        return []
    hit = " + ".join("(body LIKE ?)" for _ in words)
    rows = conn.execute(
        f"""SELECT product_id, max(hit) AS best, sum(hit > 0) AS n_chunks
            FROM (SELECT product_id, {hit} AS hit FROM chunks)
            GROUP BY product_id
            HAVING best > 0
            ORDER BY best DESC, n_chunks DESC
            LIMIT ?""",
        [f"%{w}%" for w in words] + [k],
    ).fetchall()
    return [pid for pid, _, _ in rows]
