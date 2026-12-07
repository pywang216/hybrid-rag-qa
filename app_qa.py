import time
from rag import RagService
import streamlit as st
import uuid

# 标题
st.title("智能客服")
st.divider()            # 分隔符

version = st.text_input("检索版本（如 v2，留空查全部）").strip()

if "message" not in st.session_state or st.session_state.get("active_version") != version:
    st.session_state["message"] = [
        {"role": "assistant", "content": "你好，有什么可以帮助你？"}
    ]
    st.session_state["session_id"] = str(uuid.uuid4())
    st.session_state["active_version"] = version
if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

# 在页面最下方提供用户输入栏
prompt = st.chat_input()

if prompt:

    # 在页面输出用户的提问
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role": "user", "content": prompt})

    ai_res_list = []
    with st.spinner("AI思考中..."):
        session_config = {"configurable": {"session_id": st.session_state["session_id"]}}
        res_stream = st.session_state["rag"].chain.stream(
            {"input": prompt, "version": version},
            session_config,
        )
        # yield

        def capture(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                yield chunk

        st.chat_message("assistant").write_stream(capture(res_stream, ai_res_list))
        st.session_state["message"].append({"role": "assistant", "content": "".join(ai_res_list)})

# ["a", "b", "c"]   "".join(list)    -> abc
# ["a", "b", "c"]   ",".join(list)    -> a,b,c