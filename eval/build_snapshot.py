"""Build a fresh six-chunk evaluation snapshot from the included example."""
import os
import sys
from pathlib import Path

from langchain_openai import OpenAIEmbeddings

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
import config_data as cfg
from data_preparation import prepare_documents
from vector_store import VectorStoreService

db = D / "chroma_snapshot"
if db.exists():
    raise SystemExit("Snapshot already exists. Use a clean checkout to rebuild.")
source = D.parent / "query-params.md"
docs = prepare_documents(source.read_text(encoding="utf8"), source.name)
if len(docs) != 6:
    raise ValueError("Expected six chunks")
for doc in docs:
    doc.metadata["version"] = "fastapi-md-test"
emb = OpenAIEmbeddings(model=cfg.embedding_model_name, base_url=os.environ["OPENAI_BASE_URL"],
                       check_embedding_ctx_length=False, timeout=45, max_retries=1)
VectorStoreService(emb, str(db)).vector_store.add_documents(docs)
print(db)
