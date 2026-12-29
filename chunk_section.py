"""상세 페이지를 ## 제목(구역)마다 잘라 data/chunks_section.json 에 저장한다. LLM은 부르지 않는다.

사용법: python chunk_section.py

- 모든 상품에 같은 규칙을 쓴다: 상품 소개 / 특징 / 소재와 관리 / 이런 분께 추천해요 → 조각 4개.
- 모든 상품에 비슷한 '배송과 교환' 구역은 뺀다.
- 조각마다 맨 앞에 [상품 이름 · 카테고리 · 가격 · 상품 코드] 머리말을 붙인다.
- 원문 문장은 바꾸지 않는다. 줄바꿈과 목록 기호(-)만 한 칸 띄어쓰기로 바꾼다.
"""

import json
from pathlib import Path

from chunk import header, load_products

ROOT = Path(__file__).resolve().parent
PAGES_DIR = ROOT / "data" / "pages"
OUT_PATH = ROOT / "data" / "chunks_section.json"
SKIP = {"배송과 교환"}


def split_sections(page: str) -> list[tuple[str, str]]:
    """상세 페이지를 (구역 제목, 본문) 목록으로 나눈다. 첫 ## 앞(상품 이름·코드·가격)은 머리말이 대신하므로 뺀다."""
    sections = []
    for block in page.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        lines = [line.strip().removeprefix("- ") for line in body.splitlines()]
        sections.append((title.strip(), " ".join(line for line in lines if line)))
    return sections


def make_chunks(products: dict) -> list[dict]:
    """모든 상품을 구역마다 잘라 조각 목록을 만든다."""
    chunks = []
    for path in sorted(PAGES_DIR.glob("*.md")):
        pid = path.stem
        for title, body in split_sections(path.read_text(encoding="utf-8")):
            if title not in SKIP and body:
                chunks.append({"product_id": pid, "body": f"{header(products[pid])} {body}"})
    return chunks


def main() -> None:
    chunks = make_chunks(load_products())
    OUT_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    longest = max(len(c["body"]) for c in chunks)
    print(f"조각 {len(chunks)}개를 {OUT_PATH.name} 에 저장했습니다. (가장 긴 조각 {longest}자)")


if __name__ == "__main__":
    main()
