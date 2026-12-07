import os

base_dir = os.path.dirname(os.path.abspath(__file__))
md5_path = os.path.join(base_dir, "md5.txt")

#Chroma
collection_name = "rag"
persist_directory = os.path.join(base_dir, "chroma_db")

#splitter
chunk_size = 1000
chunk_overlap = 100
separators = ["\n\n","\n",".","!","?","。","！","？"," ",""]

#
retrieval_top_k = 2

embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v4")
chat_model_name = os.getenv("CHAT_MODEL_NAME", "qwen3.8-flash")
base_url = os.getenv("OPENAI_BASE_URL")

chat_history_path = os.path.join(base_dir, "chat_history")

#混合检索配置
# 检索模式：dense 或 hybrid
retrieval_mode = "dense"

# Dense 向量检索候选数量
dense_retrieval_top_k = 5

# BM25 关键词检索候选数量
bm25_retrieval_top_k = 5

# RRF 平滑常数
rrf_k = 60