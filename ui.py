import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="JP1 マニュアル Q&A", page_icon="📘")
st.title("📘 JP1 マニュアル Q&A（RAG）")
st.caption("JP1 基本ガイド 3冊をもとに Claude が回答します。")

question = st.text_input("質問を入力してください", placeholder="例：ソフトウェアを配布する手順は？")
top_k = st.slider("参照する資料の数", 1, 10, 5)

if st.button("質問する", type="primary") and question:
    with st.spinner("資料を検索して回答を作成中..."):
        try:
            res = requests.post(API_URL, json={"question": question, "top_k": top_k}, timeout=120)
            res.raise_for_status()
            data = res.json()
        except requests.RequestException as e:
            st.error(f"APIに接続できません。uvicorn が起動しているか確認してください。\n\n{e}")
            st.stop()

    st.subheader("回答")
    st.markdown(data["answer"])

    st.subheader("参考資料")
    for s in data["sources"]:
        with st.expander(f"[{s['no']}] {s['source']}  p.{s['page']}（距離 {s['distance']}）"):
            st.write(s["excerpt"])

    st.caption(f"使用トークン: {data['input_tokens']} + {data['output_tokens']}")