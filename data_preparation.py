"""上传 TXT → 清洗 → 文档对象 → 递归分块 → 添加来源和编号
                     ↓
                    页面预览
                     ↓
                点击按钮才入库                                         """


from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config_data as config

def prepare_documents(text:str,filename:str) ->list[Document]:
    """清洗文本、分块，并为每个块保存来源和编号。"""

    #1.移除文本开头可能的BOM
    text = text.removeprefix("\ufeff")
    #2.统一换行，保留段落和代码缩进
    text = text.replace("\r\n","\n").replace("\r","\n")
    #3.跳过空白文本
    if not text.strip():
        return []

    # 4. 将正文和来源包装成 Document
    document = Document(
        page_content=text,
        metadata = {"source":filename},
    )

    #5.创建递归分块器
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separators,
        length_function=len,
        strip_whitespace=False,
    )

    chunks = splitter.split_documents([document])

    #6.过滤纯空白块

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    #7.给每个chunk赋予编号
    for index,chunk in enumerate(chunks,start=1):
        chunk.metadata['chunk_index'] = index

    return chunks

if __name__ == "__main__":
    # 直接运行此文件，检查数据准备；不会调用模型
    examples = [
        ("空白.txt", " \r\n\t"),
        ("短文.txt", "\ufeff第一段。\r\n\r\n    缩进内容\r最后一段。"),
        (
            "长文.txt",
            "请求超时通过 request_timeout 配置。\n\n" * 200,
        ),
    ]

    for filename, text in examples:
        chunks = prepare_documents(text, filename)
        print(f"\n文件：{filename}，分块数量：{len(chunks)}")

        for chunk in chunks:
            print("字符数：", len(chunk.page_content))
            print("元数据：", chunk.metadata)
            print("正文预览：", repr(chunk.page_content[:80]))