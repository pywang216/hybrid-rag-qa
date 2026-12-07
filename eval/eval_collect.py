"""默认采集 V1。传入 --model 本地模型目录时采集 BGE V2。"""
import argparse
import json
import shutil
import sys
import tempfile
import platform
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
import config_data as c
from vector_store import VectorStoreService
from ranking import rerank
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

V = "fastapi-md-test"
prompt = ChatPromptTemplate.from_messages([
    ("system", "根据参考资料回答。先核对问题指定的路径和示例，"
     "引用对应原文；若资料不足请说明。参考资料：{context}。"),
    ("system", "并且我提供用户的对话历史记录,如下:"),
    MessagesPlaceholder("history"),
    ("user", "请回答用户提问: {input}")
])

def collect(question, retriever, chain, tokenizer, model):
    row = {"user_input": question, "response": None, "hits": [],
           "retrieved_contexts": [], "retrieval_ms": None,
           "rerank_ms": None, "generation_ms": None}
    stage = "retrieval"
    start = perf_counter()
    try:
        documents = retriever.invoke(question)
        row["retrieval_ms"] = round((perf_counter() - start) * 1000, 2)

        if model is not None:
            stage = "rerank"
            start = perf_counter()
            if len(documents) != 5:
                raise ValueError("候选块数量不是 5")
            candidates, ranked = rerank(question, documents, tokenizer, model)
            row["original_top5"] = candidates
            row["ranked_top5"] = ranked

            # 只取前两名，按原排名找回 LangChain 文档。
            final_docs = []
            for item in ranked[:2]:
                final_docs.append(documents[item["original_rank"] - 1])
            documents = final_docs
            row["rerank_ms"] = round((perf_counter() - start) * 1000, 2)

        # 保存与原业务格式一致的证据，生成和评估共用这一份。
        for rank, doc in enumerate(documents, 1):
            row["hits"].append({"rank": rank, "metadata": doc.metadata})
            text = f"文档片段：{doc.page_content}\n文档元数据{doc.metadata}\n"
            row["retrieved_contexts"].append(text)

        stage = "generation"
        start = perf_counter()
        answer = chain.invoke({
            "input": question,
            "history": [],
            "context": "".join(row["retrieved_contexts"]) or "无相关资料"
        })
        if not answer.strip():
            raise ValueError("空回答")
        row["response"] = answer
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = stage + "_failed"
        row["error"] = type(exc).__name__
        row["http_status"] = getattr(exc, "status_code", None)
    row[stage + "_ms"] = round((perf_counter() - start) * 1000, 2)
    return row


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=Path)
    parser.add_argument("--hybrid", action="store_true")

    args = parser.parse_args()

    if args.hybrid and args.model is None:
        parser.error("V3.4 需要同时传入 --model")
    data = (D / "questions.jsonl").read_bytes()
    questions = []
    for line in data.decode("utf-8-sig").splitlines():
        if line.strip():
            questions.append(json.loads(line))

    if c.retrieval_top_k != 2 or not (D / "chroma_snapshot/chroma.sqlite3").is_file():
        raise ValueError("检查 Top2 和快照")
    now = datetime.now(timezone.utc)
    meta = dict(version=V, top_k=2, started=now.isoformat(), python=platform.python_version(),
                packages={p: version(p) for p in ("langchain-openai", "langchain-chroma", "chromadb")},
                questions_sha256=sha256(data).hexdigest(), embedding=c.embedding_model_name,
                generator=c.chat_model_name, collection=c.collection_name, snapshot="chroma_snapshot")
    folder = D / "results"
    k = 2
    tokenizer = None
    model = None

    # V2 才导入新依赖。整个批次只加载一次模型，单独记录加载耗时。
    if args.model:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        folder = folder / ("v3.4" if args.hybrid else "v2")
        k = 5
        start = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True)
        model.eval()
        meta["load_ms"] = round((perf_counter() - start) * 1000, 2)
        meta["reranker"] = "BAAI/bge-reranker-v2-m3"
        meta["candidate_k"] = k
        if args.hybrid:
            meta["dense_k"] = c.dense_retrieval_top_k
            meta["bm25_k"] = c.bm25_retrieval_top_k
            meta["rrf_k"] = c.rrf_k
        meta["max_length"] = 512
        meta["device"] = str(model.device)
        meta["packages"]["torch"] = version("torch")
        meta["packages"]["transformers"] = version("transformers")
        meta["retrieval_mode"] = "hybrid" if args.hybrid else "dense"

    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "ragas_samples.jsonl"
    if out.exists():
        out = out.with_stem(out.stem + now.strftime("_%Y%m%dT%H%M%S%f"))
    emb = OpenAIEmbeddings(model=c.embedding_model_name, base_url=c.base_url,
                           check_embedding_ctx_length=False, chunk_size=10, max_retries=1, timeout=90)
    chat = ChatOpenAI(model=c.chat_model_name, base_url=c.base_url, max_retries=1, timeout=120)
    chain = prompt | chat | StrOutputParser()

    # 在临时副本上查询，保护固定快照。
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = shutil.copytree(D / "chroma_snapshot", Path(tmp) / "db")
        service = VectorStoreService(emb, str(db))
        if len(service.vector_store.get(where={"version": V}, include=[])["ids"]) != 6:
            raise ValueError("快照版本块数异常")
        if args.hybrid:

            def retrieve_hybrid(question):
                return service.search_hybrid(
                    question=question,
                    version=V,
                    dense_k=c.dense_retrieval_top_k,
                    bm25_k=c.bm25_retrieval_top_k,
                    final_k=k,
                    rrf_k=c.rrf_k
                )

            retriever = RunnableLambda(retrieve_hybrid)

        else:
            retriever = service.get_retriever(V, k=k)
        print(out, flush=True)
        with out.open("x", encoding="utf8") as f:
            for q in questions:
                row = collect(q["question"], retriever, chain, tokenizer, model)
                # 生成结束才附上参考答案。
                row.update(meta)
                row["question_id"] = q["question_id"]
                row["reference"] = q["reference_answer"]
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                print(row["question_id"], row["status"], row.get("error"), flush=True)


if __name__ == "__main__":
    main()
