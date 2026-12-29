"""chunks 표의 조각마다 임베딩 벡터를 만들어 chunks_vec 표에 넣는다.

사용법: python db/load_vectors.py   (먼저 python db/load_chunks.py)

벡터가 이미 있는 조각은 건너뛴다. 벡터는 한 번 만들어 두고 검색할 때 다시 쓴다.
"""

import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.connect import connect  # noqa: E402

MODEL = "dragonkue/multilingual-e5-small-ko"


def chunks_without_vector(conn) -> list[tuple[int, str]]:
    """아직 벡터가 없는 조각의 (id, 글) 목록을 돌려준다."""
    return conn.execute(
        "SELECT id, body FROM chunks WHERE id NOT IN (SELECT rowid FROM chunks_vec) ORDER BY id"
    ).fetchall()


def main() -> None:
    conn = connect()
    todo = chunks_without_vector(conn)
    if not todo:
        total = conn.execute("SELECT count(*) FROM chunks_vec").fetchone()[0]
        print(f"모든 조각에 벡터가 있습니다. ({total}개) 새로 만들지 않습니다.")
        return

    print(f"조각 {len(todo)}개를 벡터로 바꾸는 중...")
    model = SentenceTransformer(MODEL)
    # 문서 앞에는 'passage: '를 붙인다 (e5 모델 규칙)
    vectors = model.encode([f"passage: {body}" for _, body in todo], normalize_embeddings=True)
    with conn:
        conn.executemany(
            "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
            [(cid, v.astype(np.float32).tobytes()) for (cid, _), v in zip(todo, vectors)],
        )
    print(f"벡터 {len(todo)}개를 chunks_vec 표에 넣었습니다.")


if __name__ == "__main__":
    main()
