import logging
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
data = (D / "questions.jsonl").read_bytes()
out = D / "results" / "service" / datetime.now().strftime("%Y%m%d%H%M%S%f")
out.mkdir(parents=True)
print(out, flush=True)
failed = False
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    db = shutil.copytree(D / "chroma_snapshot", Path(tmp) / "db")
    service = Pipeline(db, "fastapi-md-test", sys.argv[1])
    with (out / "samples.jsonl").open("x", encoding="utf8") as f:
        for q in map(json.loads, data.decode("utf-8-sig").splitlines()):
            row = dict(question_id=q["question_id"], user_input=q["question"],
                       reference=q["reference_answer"], questions_sha256=hashlib.sha256(data).hexdigest(),
                       retrieval_mode="hybrid", top_k=3, pipeline="service", version=service.version, retrieved_contexts=[])
            try:
                result = service.ask(q["question"], q["question_id"])
                row.update(result, response=result["answer"], decision=result["status"],
                           hits=[dict(metadata=d["metadata"]) for d in result["ranked_top5"][:3]])
                row["status"] = "ok"
                failed |= result["status"] != "answered"
            except Exception as exc:
                if getattr(exc, "code", None) == "Arrearage":
                    raise SystemExit("模型账户不可用，恢复后请重新采集")
                row.update(status="pipeline_failed", error=type(exc).__name__)
                failed = True
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(row["question_id"], row.get("decision"), row.get("error"), flush=True)
raise SystemExit(int(failed))
