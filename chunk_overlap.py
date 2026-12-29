"""미션 1의 조각(data/chunks.json)에 오버랩을 넣어 data/chunks_overlap.json 으로 저장한다.

사용법: python chunk_overlap.py                                   (data/chunks.json → data/chunks_overlap.json)
      python chunk_overlap.py <입력 파일> <출력 파일>   (예: data/chunks_section.json data/chunks_section_overlap.json)

같은 상품의 조각마다 바로 앞 조각의 마지막 문장 OVERLAP 개를 앞에 겹쳐 붙인다.
조각 경계에서 끊긴 내용도 한 조각 안에서 이어져 보이게 하려는 것이다.
겹쳐 붙인 뒤, 같은 상품의 다른 조각 안에 통째로 들어 있는 조각(완전 중복)은 뺀다.
LLM은 다시 부르지 않는다.
"""

import json
import re
import sys
from pathlib import Path

from chunk import header, load_products, normalize, strip_header

ROOT = Path(__file__).resolve().parent
IN_PATH = ROOT / "data" / "chunks.json"
OUT_PATH = ROOT / "data" / "chunks_overlap.json"

OVERLAP = 1  # 앞 조각에서 가져올 문장 수


def sentences(text: str) -> list[str]:
    """글을 문장 단위로 나눈다."""
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s]


def add_overlap(chunks: list[dict], products: dict) -> list[dict]:
    """같은 상품 안에서 앞 조각의 끝 문장을 다음 조각 앞에 붙인다."""
    result = []
    prev_pid, prev_body = None, ""
    for c in chunks:
        pid, body = c["product_id"], strip_header(c["body"])
        tail = " ".join(sentences(prev_body)[-OVERLAP:]) if pid == prev_pid else ""
        text = f"{tail} {body}".strip()
        result.append({"product_id": pid, "body": f"{header(products[pid])} {text}"})
        prev_pid, prev_body = pid, body
    return result


def remove_contained(chunks: list[dict]) -> list[dict]:
    """같은 상품의 다른 조각에 통째로 들어 있는 조각을 뺀다. (예: '상품 코드: KT-1005' 한 줄짜리 조각)"""
    texts = [normalize(strip_header(c["body"])) for c in chunks]
    keep = []
    for i, c in enumerate(chunks):
        inside = any(
            j != i and chunks[j]["product_id"] == c["product_id"] and texts[i] in texts[j]
            and (texts[i] != texts[j] or j < i)  # 똑같은 조각이 둘이면 앞의 것만 남긴다
            for j in range(len(chunks))
        )
        if not inside:
            keep.append(c)
    return keep


def main() -> None:
    in_path, out_path = (Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) == 3 else (IN_PATH, OUT_PATH)
    chunks = json.loads(in_path.read_text(encoding="utf-8"))
    overlapped = remove_contained(add_overlap(chunks, load_products()))
    out_path.write_text(json.dumps(overlapped, ensure_ascii=False, indent=2), encoding="utf-8")
    longest = max(len(c["body"]) for c in overlapped)
    print(f"조각 {len(chunks)}개에 오버랩을 넣고 완전 중복 {len(chunks) - len(overlapped)}개를 빼서 {len(overlapped)}개를 {out_path.name} 에 저장했습니다. (가장 긴 조각 {longest}자)")


if __name__ == "__main__":
    main()
