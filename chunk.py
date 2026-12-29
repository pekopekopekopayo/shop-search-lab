"""상세 페이지를 LLM에게 보내 검색용 조각으로 자르고 data/chunks.json 에 저장한다.

사용법:
    FAKE_LLM=1 python chunk.py   # LLM을 부르지 않고 흐름만 확인 (data/chunks.fake.json 에 저장)
    python chunk.py              # 실제 LLM으로 자르기 (data/chunks.json 에 저장)

저장한 파일이 이미 있으면 LLM을 다시 부르지 않는다. 다시 자르려면 파일을 지운다.
"""

import csv
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import ask

ROOT = Path(__file__).resolve().parent
PAGES_DIR = ROOT / "data" / "pages"
FAKE = os.environ.get("FAKE_LLM") == "1"
OUT_PATH = ROOT / "data" / ("chunks.fake.json" if FAKE else "chunks.json")

BATCH_SIZE = 4   # 한 번에 보낼 상세 페이지 수
WORKERS = 6      # 동시에 보낼 묶음 수
MAX_LEN = 400    # 조각 하나의 최대 글자 수

RULES = """너는 쇼핑몰 상품 상세 페이지를 검색용 조각으로 자르는 도우미다. 아래 규칙을 꼭 지켜라.

1. 뜻이 한 덩어리인 단위로 나누고, 한 조각은 400자를 넘지 않는다.
2. 원문 문장을 바꾸지 말고 그대로 옮긴다. 요약하거나 말을 바꾸거나 새 문장을 지어내지 않는다.
3. 모든 상품에 똑같은 배송·교환 안내(## 배송과 교환 구역)는 뺀다.
4. 조각마다 맨 앞에 주어진 머리말 [상품 이름 · 카테고리 · 가격 · 상품 코드]를 그대로 붙이고 한 칸 띄운 뒤 본문을 쓴다.
5. 다른 설명 없이 JSON으로만 답한다. 형식:
[{"product_id": "P001", "body": "[린넨 와이드 팬츠 · 의류 · 39,000원 · CL-1001] ..."}]
"""


def load_products() -> dict[str, dict]:
    """products.csv 를 읽어 상품 ID → 상품 정보 사전으로 돌려준다."""
    with open(ROOT / "data" / "products.csv", encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def header(product: dict) -> str:
    """조각 맨 앞에 붙일 머리말을 만든다. 예: [린넨 와이드 팬츠 · 의류 · 39,000원 · CL-1001]
    상품 코드를 넣어 두면 코드로 검색해도 그 상품의 조각이 걸린다."""
    return f"[{product['name']} · {product['category']} · {int(product['price']):,}원 · {product['sku']}]"


def make_prompt(batch: list[str], products: dict, pages: dict) -> str:
    """묶음 하나(상품 ID 몇 개)로 LLM에 보낼 프롬프트를 만든다."""
    parts = [RULES]
    for pid in batch:
        parts.append(f"=== {pid} / 머리말: {header(products[pid])} ===\n{pages[pid]}")
    return "\n\n".join(parts)


def fake_split(batch: list[str], products: dict, pages: dict) -> str:
    """FAKE_LLM=1 일 때 쓰는 가짜 답. ## 제목마다 잘라 LLM과 같은 JSON 글자로 돌려준다."""
    chunks = []
    for pid in batch:
        for section in pages[pid].split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            if title.strip() == "배송과 교환":
                continue
            chunks.append({"product_id": pid, "body": f"{header(products[pid])} {body.strip()}"})
    return json.dumps(chunks, ensure_ascii=False)


def parse_json(text: str) -> list[dict]:
    """LLM 답에서 JSON 목록 부분만 꺼내 읽는다. (```json 같은 꾸밈이 붙어 와도 괜찮게)"""
    start, end = text.find("["), text.rfind("]")
    return json.loads(text[start : end + 1])


def split_batch(batch: list[str], products: dict, pages: dict) -> list[dict]:
    """묶음 하나를 LLM에 보내 조각 목록을 받는다. 답이 JSON이 아니면 한 번 더 부른다."""
    for attempt in range(2):
        if FAKE:
            reply = fake_split(batch, products, pages)
        else:
            reply = ask(make_prompt(batch, products, pages))
        try:
            chunks = parse_json(reply)
            return [c for c in chunks if c.get("product_id") in batch and c.get("body")]
        except (json.JSONDecodeError, AttributeError):
            print(f"  {batch} 답을 JSON으로 읽지 못했습니다. (시도 {attempt + 1})")
    return []


def strip_header(body: str) -> str:
    """조각에서 [머리말]을 떼고 본문만 돌려준다."""
    return re.sub(r"^\[[^\]]*\]\s*", "", body)


def fix_headers(chunks: list[dict], products: dict) -> list[dict]:
    """LLM이 붙인 머리말을 떼고 products.csv 로 만든 정확한 머리말을 다시 붙인다."""
    return [
        {"product_id": c["product_id"], "body": f"{header(products[c['product_id']])} {strip_header(c['body'])}"}
        for c in chunks
    ]


def normalize(text: str) -> str:
    """줄 앞의 ## 와 - 기호를 지우고 공백을 한 칸으로 모은다. 원문과 글자만 비교하려고 쓴다."""
    text = re.sub(r"(^|\s)(#+|-)\s", " ", text)
    return " ".join(text.split())


def is_original(chunk: dict, pages: dict) -> bool:
    """조각의 문장이 모두 상세 페이지에 글자 그대로 들어 있는지 본다."""
    page = normalize(pages[chunk["product_id"]])
    text = normalize(strip_header(chunk["body"]))
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return all(s in page for s in sentences)


def check(chunks: list[dict], products: dict, pages: dict) -> None:
    """조각이 없는 상품, 400자가 넘는 조각, 원문에 그대로 들어 있지 않은 조각을 알려 준다."""
    has_chunk = {c["product_id"] for c in chunks}
    missing = [pid for pid in products if pid not in has_chunk]
    too_long = [c for c in chunks if len(c["body"]) > MAX_LEN]
    changed = [c for c in chunks if not is_original(c, pages)]

    print(f"\n상품 {len(has_chunk)}/{len(products)}개, 조각 {len(chunks)}개")
    print(f"조각이 없는 상품: {missing or '없음'}")
    print(f"{MAX_LEN}자가 넘는 조각: {len(too_long)}개")
    print(f"원문과 글자가 다른 조각: {len(changed)}개")
    for c in changed[:5]:
        print(f"  [{c['product_id']}] {c['body'][:100]}")


def main() -> None:
    products = load_products()
    pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(PAGES_DIR.glob("*.md"))}

    if OUT_PATH.exists():
        print(f"{OUT_PATH.name} 가 이미 있어 LLM을 부르지 않습니다. 다시 자르려면 파일을 지우세요.")
        chunks = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        fixed = fix_headers(chunks, products)
        if fixed != chunks:  # 머리말 규칙이 바뀌었으면 머리말만 고쳐 다시 저장한다 (LLM은 부르지 않음)
            chunks = fixed
            OUT_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{OUT_PATH.name} 의 머리말을 새 규칙으로 고쳐 저장했습니다.")
    else:
        ids = sorted(pages)
        batches = [ids[i : i + BATCH_SIZE] for i in range(0, len(ids), BATCH_SIZE)]
        print(f"상세 페이지 {len(ids)}개를 {len(batches)}묶음으로 나눠 {WORKERS}묶음씩 동시에 보냅니다.")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = pool.map(lambda b: split_batch(b, products, pages), batches)
            chunks = fix_headers([c for result in results for c in result], products)
        OUT_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{OUT_PATH.name} 에 저장했습니다.")

    check(chunks, products, pages)


if __name__ == "__main__":
    main()
