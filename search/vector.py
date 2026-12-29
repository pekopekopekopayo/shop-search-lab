"""벡터 검색: 질문과 뜻이 가까운 조각을 sqlite-vec 로 찾는다.

먼저 python db/load_chunks.py, python db/load_vectors.py 로 조각과 벡터를 DB에 넣어 둔다.
검색할 때는 질문 하나만 벡터로 바꾸고, 조각 벡터는 DB에 저장된 것을 쓴다.

같은 상품의 조각이 여러 개 걸리면 가장 가까운 조각의 순위만 쓴다.
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.connect import connect  # noqa: E402

MODEL = "dragonkue/multilingual-e5-small-ko"
N_CHUNKS = 50  # 상품 k개를 채우려고 넉넉히 가져올 조각 수

conn = connect()
model = SentenceTransformer(MODEL)


def embed_query(query: str) -> bytes:
    """질문을 벡터로 바꿔 sqlite-vec 에 넘길 바이트로 만든다. 질문 앞에는 'query: '를 붙인다."""
    vector = model.encode(f"query: {query}", normalize_embeddings=True)
    return vector.astype(np.float32).tobytes()


def search(query: str, k: int = 5) -> list[str]:
    """질문과 뜻이 가까운 상품부터 k개의 ID를 돌려준다."""
    rows = conn.execute(
        """SELECT c.product_id
           FROM chunks_vec v JOIN chunks c ON c.id = v.rowid
           WHERE v.embedding MATCH ? AND k = ?
           ORDER BY v.distance""",
        (embed_query(query), N_CHUNKS),
    ).fetchall()
    product_ids = list(dict.fromkeys(pid for (pid,) in rows))  # 순서를 지키며 중복 상품 빼기
    return product_ids[:k]
