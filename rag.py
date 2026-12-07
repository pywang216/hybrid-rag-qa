from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from vector_store import VectorStoreService
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.prompt_values import ChatPromptValue
from langchain_openai import ChatOpenAI
from file_storage_history import get_history
import config_data as config


def print_prompt(prompt:ChatPromptValue):#打印提示词
    print("=" * 20)
    print(prompt.to_string())
    print("=" * 20)

    return prompt

class RagService(object):
    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding = OpenAIEmbeddings(
                model=config.embedding_model_name,
                base_url=config.base_url,
                check_embedding_ctx_length=False,
                chunk_size=10,
            )
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "根据参考资料回答。先核对问题指定的路径和示例，"
                           "引用对应原文；若资料不足请说明。参考资料：{context}。"),
                ("system", "并且我提供用户的对话历史记录,如下:"),
                MessagesPlaceholder("history"),
                ("user", "请回答用户提问: {input}")
            ]
        )

        self.chat_model = ChatOpenAI(model = config.chat_model_name,base_url=config.base_url)

        self.chain = self.__get_chain()

    def __get_chain(self):
        """获取最终的执行链"""

        def format_document(docs:list[Document]):#将list[doc]转换为str
            if not docs:
                return "无相关资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据{doc.metadata}\n"

            return formatted_str

        def retrieve_documents(value: dict) -> list[Document]:

            question = value["input"]
            version = value.get("version", "")

            # 根据配置选择检索方式
            if config.retrieval_mode == "hybrid":

                return self.vector_service.search_hybrid(
                    question=question,
                    version=version,
                    dense_k=config.dense_retrieval_top_k,
                    bm25_k=config.bm25_retrieval_top_k,
                    final_k=config.retrieval_top_k,
                    rrf_k=config.rrf_k
                )

            elif config.retrieval_mode == "dense":

                retriever = self.vector_service.get_retriever(version)

                return retriever.invoke(question)

            else:
                raise ValueError("不支持的检索模式")

        def format_for_prompt_template(value):#prompt_template输入要求为字典
            # {input, context, history}
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]
            return new_value

        chain = (
                {
                    "input": RunnablePassthrough(),
                    "context": RunnableLambda(retrieve_documents) | format_document
                } | RunnableLambda(format_for_prompt_template) | self.prompt_template | print_prompt | self.chat_model |StrOutputParser()
        )
        conversation_chain = RunnableWithMessageHistory(
            chain,  # 被附加历史消息的 Runnable，通常是 chain
            get_history,  # 获取指定会话ID的历史会话的函数
            input_messages_key="input",  # 声明用户输入消息在模板中的占位符
            history_messages_key="history",  # 声明历史消息在模板中的占位符
        )
        return conversation_chain

if __name__ == "__main__":
    session_config = {
        "configurable": {
            "session_id": "user_001",
        }
    }
