import logging
import re
import jieba

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma

from langchain_core.documents import Document
import config_data as config

class VectorStoreService:
    def __init__(self,embedding,persist_directory = None):
        self.embedding = embedding

        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            #正常应用不传路径，继续使用原数据库
            #评估程序传入路径，使用数据库副本。
            persist_directory=(
                config.persist_directory
                if persist_directory is None
                else persist_directory
            ),
        )

    # =========================
    # 原有 Dense 向量检索
    # =========================
    """返回向量检索器，方便加入chain"""

    def get_retriever(self, version: str = "",k :int = None):
        if k is None:
            k = config.retrieval_top_k
        elif k < 1:
            raise ValueError("k 必须大于等于 1")
        search_kwargs = {"k": k}
        #过滤检索
        if version:
            search_kwargs["filter"] = {"version": version}

        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    #Dense检索，直接返回文档
    def search_dense(self, question, version="", k=5):

        search_filter = {"version": version} if version else None

        return self.vector_store.similarity_search(
            question,
            k=k,
            filter=search_filter
        )

    # =========================
    # 从 Chroma 读取文档
    # =========================

    def get_all_documents(self, version=""):

        if version:
            result = self.vector_store.get(
                where={"version": version},
                include=["documents", "metadatas"]
            )
        else:
            result = self.vector_store.get(
                include=["documents", "metadatas"]
            )

        documents = []

        for content, metadata in zip(
                result["documents"],
                result["metadatas"]
        ):
            doc = Document(
                page_content=content,
                metadata=metadata or {}
            )
            documents.append(doc)

        return documents


    # =========================
    # 文本分词
    # =========================

    def tokenize_text(self, text):

        # 保留完整 API 路径，例如 /items/{item_id}
        path_tokens = re.findall(
            r"/[A-Za-z0-9_./{}-]+",
            text.lower()
        )

        tokens = path_tokens.copy()

        # 提取英文标识符、数字和中文片段
        parts = re.findall(
            r"[A-Za-z_][A-Za-z0-9_]*|\d+|[\u4e00-\u9fff]+",
            text.lower()
        )

        for part in parts:

            # 中文使用 jieba 分词
            if re.search(r"[\u4e00-\u9fff]", part):

                words = jieba.cut(part)

                for word in words:
                    word = word.strip()

                    if word:
                        tokens.append(word)

            else:
                # 保留英文 API 名称和参数名
                tokens.append(part)

        return tokens


    # =========================
    # BM25 关键词检索
    # =========================

    def build_bm25(self, version):

        # 1. 获取对应版本的全部文档
        documents = self.get_all_documents(version)

        if not documents:
            return None

        # 2. 对每个文档进行分词
        tokenized_documents = []
        valid_documents = []

        for doc in documents:

            tokens = self.tokenize_text(doc.page_content)

            if tokens:
                tokenized_documents.append(tokens)
                valid_documents.append(doc)

        if not tokenized_documents:
            return None

        # 3. 创建 BM25 索引
        bm25 = BM25Okapi(tokenized_documents)

        return bm25, valid_documents, tokenized_documents

    def search_bm25(self, question, version="", k=5):
        cached = getattr(self, "bm25_snapshot", {})
        index = cached[version] if version in cached else self.build_bm25(version)
        if index is None:
            return []
        bm25, valid_documents, tokenized_documents = index

        # 4. 对用户问题分词
        query_tokens = self.tokenize_text(question)

        if not query_tokens:
            return []

        # 5. 计算每个文档的相关性分数
        scores = bm25.get_scores(query_tokens)

        # 检查查询词是否真的出现在任何文档中
        has_match = False

        for query_token in query_tokens:
            for doc_tokens in tokenized_documents:
                if query_token in doc_tokens:
                    has_match = True
                    break

            if has_match:
                break

        # 完全没有关键词匹配，返回空列表
        if not has_match:
            return []

        # 6. 按分数从高到低排序
        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        # 7. 返回前 K 个文档
        result_documents = []

        for index in ranked_indexes[:k]:
            result_documents.append(valid_documents[index])

        return result_documents

# =========================
# 文档唯一标识
# =========================

    def get_document_key(self, doc):

        return (
            doc.metadata.get("version", ""),
            doc.metadata.get("source", ""),
            doc.metadata.get("chunk_index", -1),
            doc.page_content
        )



 # =========================
    # RRF 混合检索
    # =========================

    def search_hybrid(
        self,
        question,
        version="",
        dense_k=5,
        bm25_k=5,
        final_k=2,
        rrf_k=60
    ):

        if rrf_k < 1:
            raise ValueError("rrf_k 必须大于等于 1")

        # 1. 分别执行两路检索
        dense_docs = self.search_dense(
            question, version, dense_k
        )

        try:
            bm25_docs = self.search_bm25(
                question, version, bm25_k
            )

        except Exception as e:
            logging.getLogger(__name__).warning("bm25_fallback error=%s", type(e).__name__)
            return dense_docs[:final_k]

        # 2. 保存每个文档的 RRF 分数
        scores = {}

        # 3. 保存文档对象
        documents = {}

        # 4. 累加 Dense 的排名贡献
        for rank, doc in enumerate(dense_docs, start=1):

            key = self.get_document_key(doc)

            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

            documents[key] = doc

        # 5. 累加 BM25 的排名贡献
        for rank, doc in enumerate(bm25_docs, start=1):

            key = self.get_document_key(doc)

            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

            documents[key] = doc

        # 6. 根据 RRF 分数排序
        ranked_keys = sorted(
            scores,
            key=lambda key: scores[key],
            reverse=True
        )

        # 7. 返回最终 Top K
        result = []

        for key in ranked_keys[:final_k]:
            result.append(documents[key])

        return result
