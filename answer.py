"""검색 결과를 근거로 LLM이 손님 질문에 답한다. (RAG: 검색 + 답 쓰기)

사용법: python answer.py <search 폴더의 파일 이름> "질문"
예시:   python answer.py vector "세탁기로 빨 수 있는 패딩 있어요?"
        python answer.py vector "세탁기로 빨 수 있는 패딩 있어요?" --dry-run   # LLM에 보낼 글만 보기

1. 검색 파일의 search()로 상품 3개를 찾는다.
2. 그 상품의 상세 페이지 구역을 근거로 모아 프롬프트를 만든다.
3. LLM에게 "근거만 보고 답하고, 쓴 근거의 상품 ID를 답 끝에 [P002]처럼 한 번만 붙여라"라고 시킨다.
"""

import csv
import importlib
import re
import sys
from pathlib import Path

from llm import ask

ROOT = Path(__file__).resolve().parent
TOP = 3
SKIP = {"배송과 교환"}  # 모든 상품에 똑같아 답에 도움이 안 되는 구역

SYSTEM = """너는 쇼핑몰 상담원이다.
아래 [근거]에 적힌 내용만 보고 손님 질문에 한국어로 짧게 답해라.
문장마다 상품 ID를 붙이지 말고, 답에 쓴 근거의 상품 ID를 답 맨 끝에 [P002]처럼 한 번씩만 붙여라.
근거에 없는 내용은 지어내지 말고 "자료에서 찾을 수 없습니다"라고 답해라.
찾는 상품이 근거에 없으면 "자료에서 찾을 수 없습니다"라고만 답하고, 다른 상품을 추천하거나 상품 ID를 붙이지 마라."""


def load_products() -> dict[str, dict]:
    """products.csv 를 읽어 상품 ID → 상품 정보 사전으로 돌려준다. 근거에 카테고리와 가격을 넣으려고 쓴다."""
    with open(ROOT / "data" / "products.csv", encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


PRODUCTS = load_products()


def sections(product_id: str) -> list[str]:
    """상세 페이지를 ## 구역별로 나눠 '상품 이름 (카테고리 · 가격) - 구역: 내용' 줄로 돌려준다.
    가격은 ## 구역 밖(페이지 맨 위)에 있어서, 이름 옆에 붙여 줘야 '얼마예요?'에 답할 수 있다."""
    text = (ROOT / "data" / "pages" / f"{product_id}.md").read_text(encoding="utf-8")
    p = PRODUCTS[product_id]
    name = f"{p['name']} ({p['category']} · {int(p['price']):,}원)"
    lines = []
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        if title.strip() in SKIP:
            continue
        lines.append(f"{name} - {title.strip()}: {' '.join(body.split())}")
    return lines


def build_prompt(question: str, product_ids: list[str]) -> str:
    """찾은 상품의 구역을 근거로 붙인 프롬프트를 만든다."""
    evidence = [f"[{pid}] {line}" for pid in product_ids for line in sections(pid)]
    return "[근거]\n" + "\n".join(evidence) + f"\n\n[질문]\n{question}"


def keep_first_ids(text: str) -> str:
    """같은 상품 ID가 여러 번 나오면 처음 것만 남긴다. LLM이 문장마다 [P002]를 붙여도 한 번만 보이게 한다."""
    seen = set()

    def keep_once(match: re.Match) -> str:
        if match.group(1) in seen:
            return ""
        seen.add(match.group(1))
        return match.group(0)

    text = re.sub(r"\s*\[(P\d{3})\]", keep_once, text)
    return re.sub(r" +([.,])", r"\1", text)  # ID를 지운 자리에 남은 '내용 .' 띄어쓰기를 정리한다


def answer(search_name: str, question: str) -> tuple[str, list[str]]:
    """검색 → 프롬프트 → LLM 순서로 답과 근거 상품 ID를 돌려준다."""
    sys.path.insert(0, str(ROOT))
    search = importlib.import_module(f"search.{search_name}").search
    found = list(dict.fromkeys(search(question, k=TOP * 4)))[:TOP]
    return keep_first_ids(ask(build_prompt(question, found), system=SYSTEM)), found


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--dry-run"]
    if len(args) != 2:
        print(__doc__)
        sys.exit(1)
    if "--dry-run" in sys.argv:
        sys.path.insert(0, str(ROOT))
        search = importlib.import_module(f"search.{args[0]}").search
        found = list(dict.fromkeys(search(args[1], k=TOP * 4)))[:TOP]
        print(SYSTEM + "\n\n" + build_prompt(args[1], found))
        return
    text, found = answer(args[0], args[1])
    print(text)
    print("\n근거로 쓴 상품:", ", ".join(found))


if __name__ == "__main__":
    main()
