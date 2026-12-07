
"""
基于Streamlit完成WEB网页上传服务

Streamlit:当WEB页面发生变化，则代码重新执行一遍,需要通过session_state：dic来维护

"""
import streamlit as st
import time
from knowledge_base import KnowledgeBaseService
from data_preparation import prepare_documents

#添加网页标题
st.title("知识库更新服务")

#file_uploader
uploader_file = st.file_uploader(
    label="请上传txt或Markdown文件",
    type=["txt","md"],
    accept_multiple_files=False,
)

if uploader_file is not None:
    file_name = uploader_file.name
    file_type = uploader_file.type
    file_size = uploader_file.size / 1024

    st.subheader(f"文件名{file_name}")
    #显示正常大小的文本
    st.write(f"格式：{file_type}，大小：{file_size:.2f}KB")
    #需要拿来参考的文档版本
    version = st.text_input("文档版本（如 v2，可留空）").strip()

    #get_value ->bytes ->decode("utf-8")
    try:
        text = uploader_file.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        st.error("文件编码不正确，请保存为 UTF-8 编码后重新上传。")
        st.stop()

    # 先准备文档；这一步不调用模型
    chunks = prepare_documents(text, file_name)

    if not chunks:
        st.warning("文件没有可入库的有效文本。")
        st.stop()

    st.write(f"分块数量：{len(chunks)}")
    st.caption("下面预览前 5 个文本块。")

    for chunk in chunks[:5]:
        index = chunk.metadata["chunk_index"]
        char_count = len(chunk.page_content)

        with st.expander(f"第 {index} 块 · {char_count} 个字符"):
            st.json(chunk.metadata)
            st.code(chunk.page_content, language="text")

    # 用户检查分块后，再决定是否入库
    if st.button("确认入库"):
        with st.spinner("正在载入知识库……"):
            if "service" not in st.session_state:
                st.session_state["service"] = KnowledgeBaseService()

            result = st.session_state["service"].upload_by_str(
                text,
                file_name,
                version = version,
            )

        st.write(result)