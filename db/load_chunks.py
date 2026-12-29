"""미션 1에서 만든 data/chunks.json 의 조각을 chunks 표에 넣는다.

사용법: python db/load_chunks.py                          (data/chunks.json)
      python db/load_chunks.py data/chunks_overlap.json  (다른 조각 파일)

chunks 표에 이미 조각이 있으면 다시 넣지 않는다. (chunks_vec 의 rowid 가 chunks.id 와 같아야 하므로
id 가 바뀌지 않게 한다.) 조각을 바꿔 다시 넣으려면 python db/load_data.py 로 DB를 처음 상태로 되돌린다.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chunk import normalize, strip_header  # noqa: E402
from db.connect import connect  # noqa: E402


def page_sections(page: str) -> dict[str, str]:
    """상세 페이지를 ## 제목별로 나눠 {제목: 정리한 본문} 으로 돌려준다.
    첫 ## 앞(상품 코드·카테고리·가격)은 '상품 정보' 구역으로 본다."""
    head, *blocks = page.split("\n## ")
    sections = {"상품 정보": normalize(head)}
    for block in blocks:
        title, _, body = block.partition("\n")
        sections[title.strip()] = normalize(body)
    return sections


def guess_section(body: str, sections: dict[str, str]) -> str:
    """조각 본문의 글이 가장 많이 들어 있는 구역 이름을 고른다."""
    words = normalize(strip_header(body)).split()
    best = max(sections, key=lambda t: sum(w in sections[t] for w in words))
    return best if words else "기타"


def main() -> None:
    conn = connect()
    count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    if count:
        print(f"chunks 표에 이미 조각 {count}개가 있어 넣지 않습니다.")
        return

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "chunks.json"
    chunks = json.loads(path.read_text(encoding="utf-8"))
    pages = dict(conn.execute("SELECT product_id, body FROM pages"))
    rows = []
    for i, c in enumerate(chunks, start=1):
        section = guess_section(c["body"], page_sections(pages[c["product_id"]]))
        rows.append((i, c["product_id"], section, c["body"]))

    with conn:
        conn.executemany("INSERT INTO chunks (id, product_id, section, body) VALUES (?, ?, ?, ?)", rows)
    print(f"{path.name} 의 조각 {len(rows)}개를 chunks 표에 넣었습니다.")


if __name__ == "__main__":
    main()
