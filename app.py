"""상품 검색 챗봇 웹사이트의 뼈대.

실행: python -m streamlit run app.py

질문을 넣으면 answer.py의 answer()가 검색 → 근거 모으기 → LLM 답 쓰기를 하고,
화면에는 AI 답과 근거로 쓴 상품 3개를 보여 준다.
LLM 없이 화면만 확인하려면: FAKE_LLM=1 python -m streamlit run app.py
"""

import csv
import subprocess
from pathlib import Path

import streamlit as st

from answer import answer

ROOT = Path(__file__).resolve().parent

# 화면에 보여 줄 검색 방식 이름. 여기에 없는 파일은 파일 이름이 그대로 나온다.
SEARCH_LABELS = {
    "random_baseline": "무작위 (비교용)",
    "keyword": "글자로 찾기 (미션 2)",
    "vector": "뜻으로 찾기 (미션 3)",
    "my_best": "개선한 검색 (미션 4)",
}

with open(ROOT / "data" / "products.csv", encoding="utf-8") as f:
    PRODUCTS = {row["id"]: row for row in csv.DictReader(f)}


def show_products(product_ids: list[str]) -> None:
    """찾은 상품을 카드로 나란히 보여 준다."""
    for column, pid in zip(st.columns(len(product_ids)), product_ids):
        product = PRODUCTS[pid]
        with column.container(border=True):
            st.caption(f"{pid} · {product['category']}")
            st.markdown(f"**{product['name']}**")
            st.write(f"{int(product['price']):,}원")


st.set_page_config(page_title="상품 검색 챗봇", page_icon="🛍️")
st.title("🛍️ 상품 검색 챗봇")

names = sorted(p.stem for p in (ROOT / "search").glob("*.py") if p.stem != "__init__")
default = names.index("my_best") if "my_best" in names else 0  # 처음에는 가장 잘 찾는 검색을 고른다
search_name = st.sidebar.selectbox(
    "검색 방식", names, index=default, format_func=lambda n: SEARCH_LABELS.get(n, n)
)

question = st.text_input("무엇을 찾으세요?", placeholder="예: 여름에 입기 시원한 바지")

if question:
    st.subheader("AI 답변")
    try:
        with st.spinner("상품을 찾고 답을 쓰는 중..."):
            text, found = answer(search_name, question)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as error:
        st.error(f"AI를 부르지 못했습니다. 터미널에서 `claude` 로그인을 확인하세요. ({error})")
        st.stop()
    st.write(text)

    st.subheader("참고한 상품")
    show_products(found)
